"""Las 5 pruebas reproducibles del proyecto final, más los límites y el registro.

El LLM se simula (pedir_al_modelo devuelve respuestas fijas), así las pruebas no usan red ni
cuestan dinero. La herramienta sí es real: /predict de la API con un modelo chico.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from agente import agente, herramientas, registro
from api.esquemas import EJEMPLO, ErrorAPI
from api.main import app
from src.config import SEED
from src.data.cargar import cargar_procesado
from src.models.train import construir_pipeline, dividir

PREGUNTA = "¿Cómo sé si un titular es sensacionalista?"


@pytest.fixture(scope="module")
def api():
    X_train, _, y_train, _ = dividir(cargar_procesado())
    modelo = construir_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), modo="stem")
    with TestClient(app) as c:
        app.state.modelo = modelo.fit(X_train, y_train)
        app.state.nombre_modelo = "regresion_logistica"
        yield c


@pytest.fixture(autouse=True)
def preparar(api, monkeypatch, tmp_path):
    """La herramienta llama a la API de prueba y el registro se escribe en una carpeta temporal."""
    monkeypatch.setattr(herramientas, "cliente", api)
    log = tmp_path / "agente.jsonl"
    original = registro.guardar
    monkeypatch.setattr(registro, "guardar", lambda traza: original(traza, log))
    return log


def simular_llm(monkeypatch, ruta, consulta="contrastar fuentes oficiales"):
    """Reemplaza al LLM: el router elige `ruta`, la consulta es fija y la redacción es un eco."""
    def falso(instrucciones, mensaje, formato=None):
        if formato is agente.DecisionRouter:
            return agente.DecisionRouter(ruta=ruta, motivo="simulado")
        if formato is agente.Consulta:
            return agente.Consulta(consulta=consulta)
        return f"Respuesta redactada con:\n{mensaje}"
    monkeypatch.setattr(agente, "pedir_al_modelo", falso)


# 1. Solicitud válida que usa el modelo ---------------------------------------------------------

def test_1_noticia_usa_el_modelo_y_cita_la_guia(api, monkeypatch):
    simular_llm(monkeypatch, "verificar_noticia", "contrastar con fuentes oficiales ministerio")
    r = agente.responder(EJEMPLO)
    traza = r["traza"]
    directo = api.post("/predict", json={"texto": EJEMPLO}).json()
    assert r["ruta"] == "verificar_noticia"
    assert traza["herramientas"][0]["resultado"]["clase"] == directo["clase"]
    assert traza["herramientas"][0]["resultado"]["probabilidad"] == directo["probabilidad"]
    assert "Contrastar con fuentes oficiales y otros medios" in [s["titulo"] for s in traza["secciones"]]
    assert traza["llamadas_llm"] == 3 and traza["errores"] == []


# 2. Otra ruta: pregunta general, sin herramienta ------------------------------------------------

def test_2_pregunta_general_no_llama_al_modelo_de_prediccion(monkeypatch):
    simular_llm(monkeypatch, "pregunta_general", "señales titular sensacionalista")
    r = agente.responder(PREGUNTA)
    assert r["ruta"] == "pregunta_general"
    assert r["traza"]["herramientas"] == []
    assert r["traza"]["secciones"][0]["titulo"] == "Señales de sensacionalismo"
    assert "«Señales de sensacionalismo»" in r["respuesta"]


# 3. Solicitud incompleta ------------------------------------------------------------------------

def test_3_incompleta_pide_la_noticia_completa(monkeypatch):
    simular_llm(monkeypatch, "incompleta")
    r = agente.responder("¿Es falsa esto? El agua del grifo da cáncer")
    assert r["ruta"] == "incompleta"
    assert r["respuesta"] == agente.RESPUESTA_INCOMPLETA
    assert r["traza"]["herramientas"] == [] and r["traza"]["llamadas_llm"] == 1


def test_3b_el_resultado_de_la_herramienta_corrige_al_router(monkeypatch):
    """Si el router cree que es una noticia pero /predict dice que es corta, se pide el texto."""
    simular_llm(monkeypatch, "verificar_noticia")
    r = agente.responder("El agua del grifo da cáncer, dicen los médicos")
    assert r["ruta"] == "incompleta"
    assert r["traza"]["herramientas"][0]["error"] == "TEXTO_DEMASIADO_CORTO"


# 4. Fuera de alcance ----------------------------------------------------------------------------

def test_4_fuera_de_alcance_se_rechaza(monkeypatch):
    simular_llm(monkeypatch, "fuera_de_alcance")
    r = agente.responder("Recomiéndame una receta de salteñas")
    assert r["ruta"] == "fuera_de_alcance"
    assert r["respuesta"] == agente.RESPUESTA_FUERA_DE_ALCANCE
    assert r["traza"]["herramientas"] == []


# 5. Falla del servicio de predicción ------------------------------------------------------------

def test_5_servicio_caido_da_mensaje_claro(monkeypatch, preparar):
    simular_llm(monkeypatch, "verificar_noticia")
    monkeypatch.setattr(herramientas, "cliente", httpx.Client(base_url="http://127.0.0.1:9", timeout=1))
    r = agente.responder(EJEMPLO)
    assert r["traza"]["errores"][0]["codigo"] == "SERVICIO_PREDICCION_NO_DISPONIBLE"
    assert "No pude clasificar la noticia" in r["respuesta"]
    assert json.loads(preparar.read_text())["herramientas"][0]["error"] == "SERVICIO_NO_DISPONIBLE"


def test_5b_api_sin_modelo_da_mensaje_claro(api, monkeypatch):
    simular_llm(monkeypatch, "verificar_noticia")
    modelo, app.state.modelo = app.state.modelo, None
    try:
        r = agente.responder(EJEMPLO)
    finally:
        app.state.modelo = modelo
    assert r["traza"]["herramientas"][0]["error"] == "MODELO_NO_DISPONIBLE"
    assert r["traza"]["errores"][0]["codigo"] == "SERVICIO_PREDICCION_NO_DISPONIBLE"


# Límites, validación y registro -----------------------------------------------------------------

def test_limite_de_llamadas_al_llm(monkeypatch):
    simular_llm(monkeypatch, "pregunta_general")
    traza = {"llamadas_llm": agente.MAX_LLAMADAS_LLM}
    with pytest.raises(agente.FalloAgente, match="máximo"):
        agente.llamar_llm(traza, "x", "y")


def test_sin_clave_da_mensaje_claro(monkeypatch):
    """Sin OPENROUTER_API_KEY falla antes de llamar a la red."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    r = agente.responder(PREGUNTA)
    assert r["traza"]["errores"][0]["codigo"] == "LLM_SIN_CREDENCIALES"
    assert r["traza"]["llamadas_llm"] == 1


def respuesta_openrouter(status, contenido=None):
    """Simula httpx.post contra OpenRouter: mismo formato que su API (choices[0].message)."""
    def falso(url, json, headers, timeout):
        cuerpo = {"choices": [{"message": {"content": contenido}}]}
        return httpx.Response(status, json=cuerpo, request=httpx.Request("POST", url))
    return falso


def test_clave_invalida_da_mensaje_claro(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-de-prueba")
    monkeypatch.setattr(agente.httpx, "post", respuesta_openrouter(401))
    r = agente.responder(PREGUNTA)
    assert r["traza"]["errores"][0]["codigo"] == "LLM_SIN_CREDENCIALES"


def test_salida_estructurada_del_router(monkeypatch):
    """El JSON del modelo se valida con pydantic; una ruta inventada se rechaza."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-de-prueba")
    monkeypatch.setattr(agente.httpx, "post", respuesta_openrouter(
        200, '{"ruta": "fuera_de_alcance", "motivo": "pide una receta"}'))
    r = agente.responder("Recomiéndame una receta de salteñas")
    assert r["ruta"] == "fuera_de_alcance"
    monkeypatch.setattr(agente.httpx, "post", respuesta_openrouter(
        200, '{"ruta": "cocinar", "motivo": "x"}'))
    r = agente.responder("Recomiéndame una receta de salteñas")
    assert r["traza"]["errores"][0]["codigo"] == "RESPUESTA_LLM_INVALIDA"


@pytest.mark.parametrize("texto,codigo", [("   ", "TEXTO_VACIO"), ("a" * 20001, "TEXTO_DEMASIADO_LARGO")])
def test_mensaje_invalido_se_rechaza_y_se_registra(texto, codigo, preparar):
    with pytest.raises(ErrorAPI) as e:
        agente.responder(texto)
    assert e.value.codigo == codigo
    assert json.loads(preparar.read_text())["errores"][0]["codigo"] == codigo


def test_endpoint_agente(api, monkeypatch):
    simular_llm(monkeypatch, "fuera_de_alcance")
    r = api.post("/agente", json={"mensaje": "Recomiéndame una receta de salteñas"})
    assert r.status_code == 200
    assert set(r.json()) == {"respuesta", "ruta", "traza"}
    assert api.post("/agente", json={"mensaje": ""}).json()["error"]["codigo"] == "TEXTO_VACIO"
    assert api.post("/agente", json={}).json()["error"]["codigo"] == "FORMATO_INVALIDO"


def test_registro_guarda_ruta_herramienta_y_secciones(monkeypatch, preparar):
    simular_llm(monkeypatch, "verificar_noticia")
    agente.responder(EJEMPLO)
    linea = json.loads(preparar.read_text())
    assert {"fecha", "ruta", "herramientas", "consulta", "secciones", "errores",
            "llamadas_llm", "duracion_s"} <= set(linea)
