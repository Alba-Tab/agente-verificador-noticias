"""Agente de verificación de noticias: Router y especialistas + Prompt chaining.

Una solicitud recorre, como máximo, estos pasos:
  1. Validar el mensaje (código).
  2. Router (LLM #1): el modelo elige la ruta. Aquí se decide si pedir información, rechazar
     o ejecutar una operación.
  3. Especialista de la ruta:
       - incompleta / fuera_de_alcance: respuesta fija, sin herramientas.
       - verificar_noticia: herramienta clasificar_noticia (POST /predict del primer parcial).
       - pregunta_general: pasa directo a la cadena.
  4. Cadena fija (el código decide el orden):
       LLM #2 arma una consulta -> el recuperador busca en la guía -> LLM #3 redacta citando.

Límites: MAX_LLAMADAS_LLM al LLM y MAX_LLAMADAS_HERRAMIENTA a /predict por solicitud.
"""

import os
import time
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from agente import herramientas, recuperador, registro
from api.esquemas import ErrorAPI
from src.config import (ESFUERZO_LLM, LONGITUD_MAX_TEXTO, MAX_CHARS_NOTICIA_LLM,
                        MAX_CHARS_REGISTRO, MAX_LLAMADAS_HERRAMIENTA, MAX_LLAMADAS_LLM,
                        MODELO_AGENTE, TIMEOUT_LLM, UMBRAL_DUDOSO, URL_LLM)

RUTAS = ("verificar_noticia", "pregunta_general", "incompleta", "fuera_de_alcance")


class DecisionRouter(BaseModel):
    model_config = ConfigDict(extra="forbid")  # el esquema estricto exige additionalProperties: false
    ruta: Literal[RUTAS]
    motivo: str


class Consulta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consulta: str


class FalloAgente(Exception):
    """Fallo durante la ejecución: se registra y se le explica al usuario en el chat."""

    def __init__(self, codigo: str, mensaje: str):
        super().__init__(mensaje)
        self.codigo, self.mensaje = codigo, mensaje


PROMPT_ROUTER = """Eres el router de un asistente que ayuda a verificar noticias en español.
Clasifica el mensaje del usuario en una sola ruta:
- verificar_noticia: pega el texto de una noticia (titular y al menos un párrafo) para saber si es falsa.
- pregunta_general: pregunta cómo verificar noticias, cómo reconocer desinformación o qué hacer con una noticia dudosa, sin pegar una noticia.
- incompleta: quiere verificar algo, pero solo da un titular, una frase suelta o un enlace, sin el texto de la noticia.
- fuera_de_alcance: cualquier otro tema (recetas, tareas, programación, conversación) o una noticia en otro idioma.
En "motivo" explica en una frase por qué elegiste esa ruta."""

PROMPT_CONSULTA = """Vas a buscar en una guía de verificación de noticias las secciones que ayudan
en la situación que se describe. Escribe una consulta de búsqueda en español de 5 a 12 palabras
clave, sin explicaciones."""

PROMPT_REDACCION = """Eres un asistente que ayuda a verificar noticias. Responde en español,
en 3 a 6 oraciones, con pasos concretos que la persona pueda hacer.
- Usa solo las secciones de la guía que se te entregan y cita cada una por su título entre
  comillas latinas, por ejemplo: según «Revisar la fuente».
- Si hay un resultado del clasificador, preséntalo como la estimación de un modelo estadístico
  que solo mira las palabras, no como un veredicto.
- Si no se entrega ninguna sección, dilo y da un solo consejo general breve."""

RESPUESTA_INCOMPLETA = (
    "Para analizarla necesito la noticia completa: pega el titular y el cuerpo "
    "(al menos un párrafo). Con una frase suelta o solo un enlace no hay base para decidir."
)
RESPUESTA_FUERA_DE_ALCANCE = (
    "Solo puedo ayudarte con noticias en español: pega una noticia completa para estimar si "
    "es falsa y recomendarte qué revisar, o pregúntame cómo verificar una noticia."
)


def validar_mensaje(texto: str) -> str:
    """Mismo formato de error que la API del parcial (contrato C8)."""
    if not texto.strip():
        raise ErrorAPI("TEXTO_VACIO", "El mensaje no puede estar vacío.")
    if len(texto) > LONGITUD_MAX_TEXTO:
        raise ErrorAPI("TEXTO_DEMASIADO_LARGO",
                       f"El mensaje no puede superar los {LONGITUD_MAX_TEXTO} caracteres.")
    return texto.strip()


def pedir_al_modelo(instrucciones: str, mensaje: str, formato=None):
    """Una llamada a OpenRouter (API compatible con la de OpenAI). Con formato, el modelo
    responde un JSON que cumple el esquema de pydantic y se devuelve validado; si no, texto.

    Es lo único que reemplazan los tests: así el resto del agente se prueba sin red.

    Formato tomado de la documentación de OpenRouter:
    - pedido y respuesta: https://openrouter.ai/docs/api-reference/overview
    - response_format con json_schema: https://openrouter.ai/docs/features/structured-outputs
    - reasoning.effort: https://openrouter.ai/docs/use-cases/reasoning-tokens
    """
    clave = os.getenv("OPENROUTER_API_KEY")
    if not clave:
        raise FalloAgente("LLM_SIN_CREDENCIALES",
                          "El asistente no está configurado: falta OPENROUTER_API_KEY en el archivo .env.")
    pedido = {"model": MODELO_AGENTE,
              "messages": [{"role": "system", "content": instrucciones},
                           {"role": "user", "content": mensaje}],
              "reasoning": {"effort": ESFUERZO_LLM}}
    if formato:
        pedido["response_format"] = {"type": "json_schema", "json_schema": {
            "name": formato.__name__, "strict": True, "schema": formato.model_json_schema()}}
    r = httpx.post(URL_LLM, json=pedido, headers={"Authorization": f"Bearer {clave}"},
                   timeout=TIMEOUT_LLM)
    r.raise_for_status()
    texto = r.json()["choices"][0]["message"]["content"]
    if not texto:
        raise FalloAgente("RESPUESTA_LLM_INVALIDA", "El modelo no devolvió una respuesta.")
    return formato.model_validate_json(texto) if formato else texto


def llamar_llm(traza: dict, instrucciones: str, mensaje: str, formato=None):
    """Cuenta las llamadas, aplica el límite y traduce los errores de red a un FalloAgente."""
    if traza["llamadas_llm"] >= MAX_LLAMADAS_LLM:
        raise FalloAgente("LIMITE_LLM", "Se alcanzó el máximo de llamadas al modelo de lenguaje.")
    traza["llamadas_llm"] += 1
    try:
        return pedir_al_modelo(instrucciones, mensaje, formato)
    except httpx.HTTPStatusError as e:
        codigo = e.response.status_code
        if codigo == 401:
            raise FalloAgente("LLM_SIN_CREDENCIALES",
                              "La clave de OpenRouter no es válida.") from e
        if codigo == 402:
            raise FalloAgente("LLM_SIN_CREDITO", "La cuenta de OpenRouter no tiene crédito.") from e
        raise FalloAgente("LLM_NO_DISPONIBLE",
                          f"El modelo de lenguaje respondió con error {codigo}.") from e
    except httpx.HTTPError as e:  # no conecta o pasa el timeout
        raise FalloAgente("LLM_NO_DISPONIBLE",
                          "No se pudo conectar con el modelo de lenguaje. Intenta de nuevo.") from e
    except (ValidationError, KeyError, IndexError) as e:
        raise FalloAgente("RESPUESTA_LLM_INVALIDA",
                          "El modelo devolvió una respuesta con formato inválido.") from e


def clasificar(texto: str, traza: dict) -> dict:
    """Ejecuta la herramienta respetando el límite y registra su resultado o su error."""
    if len(traza["herramientas"]) >= MAX_LLAMADAS_HERRAMIENTA:
        raise FalloAgente("LIMITE_HERRAMIENTA", "Se alcanzó el máximo de llamadas a herramientas.")
    try:
        prediccion = herramientas.clasificar_noticia(texto)
    except herramientas.ErrorHerramienta as e:
        traza["herramientas"].append({"nombre": "clasificar_noticia", "error": e.codigo,
                                      "mensaje": e.mensaje})
        raise
    traza["herramientas"].append({"nombre": "clasificar_noticia", "resultado": prediccion})
    return prediccion


def cadena(situacion: str, traza: dict) -> str:
    """Prompt chaining: consulta (LLM) -> búsqueda en la guía (código) -> redacción (LLM)."""
    consulta = llamar_llm(traza, PROMPT_CONSULTA, situacion, Consulta).consulta
    secciones = recuperador.buscar(consulta)
    traza["consulta"] = consulta
    traza["secciones"] = [{"titulo": s["titulo"], "similitud": s["similitud"]} for s in secciones]
    guia = "\n\n".join(f"«{s['titulo']}»\n{s['texto']}" for s in secciones) or "(ninguna sección relevante)"
    return llamar_llm(traza, PROMPT_REDACCION, f"{situacion}\n\nSecciones de la guía:\n{guia}")


def resolver(texto: str, traza: dict) -> str:
    decision = llamar_llm(traza, PROMPT_ROUTER, texto, DecisionRouter)
    traza["ruta"], traza["motivo"] = decision.ruta, decision.motivo

    if decision.ruta == "incompleta":
        return RESPUESTA_INCOMPLETA
    if decision.ruta == "fuera_de_alcance":
        return RESPUESTA_FUERA_DE_ALCANCE
    if decision.ruta == "pregunta_general":
        return cadena(f"Pregunta del usuario: {texto}", traza)

    try:
        p = clasificar(texto, traza)
    except herramientas.ErrorHerramienta as e:
        if e.codigo == "TEXTO_DEMASIADO_CORTO":  # el resultado de la herramienta corrige al router
            traza["ruta"] = "incompleta"
            return RESPUESTA_INCOMPLETA
        raise FalloAgente("SERVICIO_PREDICCION_NO_DISPONIBLE",
                          f"No pude clasificar la noticia: {e.mensaje} Intenta de nuevo en unos "
                          "minutos y, mientras tanto, no la compartas sin verificarla.") from e
    dudoso = p["probabilidad"] < UMBRAL_DUDOSO
    traza["no_concluyente"] = dudoso
    situacion = (f"El clasificador estima que la noticia es {p['clase']} con probabilidad "
                 f"{p['probabilidad']:.0%}."
                 + (" El resultado NO es concluyente." if dudoso else "")
                 + f"\n\nNoticia:\n{texto[:MAX_CHARS_NOTICIA_LLM]}")
    return cadena(situacion, traza)


def responder(texto: str) -> dict:
    """Punto de entrada del agente. Devuelve {respuesta, ruta, traza} y siempre deja registro.

    Un mensaje inválido sale como ErrorAPI (422). Un fallo durante la ejecución se explica en
    la respuesta para que el chat muestre un mensaje claro.
    """
    inicio = time.perf_counter()
    traza = {"entrada": texto[:MAX_CHARS_REGISTRO], "ruta": None, "herramientas": [], "errores": [],
             "llamadas_llm": 0}
    try:
        respuesta = resolver(validar_mensaje(texto), traza)
    except FalloAgente as e:
        traza["errores"].append({"codigo": e.codigo, "mensaje": e.mensaje})
        respuesta = e.mensaje
    except Exception as e:  # mensaje inválido (ErrorAPI, 422) o error inesperado (500)
        traza["errores"].append({"codigo": getattr(e, "codigo", "ERROR_INTERNO"),
                                 "mensaje": getattr(e, "mensaje", str(e))})
        raise
    finally:
        traza["duracion_s"] = round(time.perf_counter() - inicio, 2)
        registro.guardar(traza)
    return {"respuesta": respuesta, "ruta": traza["ruta"], "traza": traza}
