"""Herramienta del agente: el servicio de predicción del primer parcial (POST /predict).

El agente no carga el modelo: lo usa a través de su API, igual que el frontend.
"""

import httpx

from src.config import TIMEOUT_HERRAMIENTA, URL_PREDICCION

# Los tests lo reemplazan por un TestClient de la API o por una URL caída.
cliente = httpx.Client(base_url=URL_PREDICCION, timeout=TIMEOUT_HERRAMIENTA)


class ErrorHerramienta(Exception):
    def __init__(self, codigo: str, mensaje: str):
        super().__init__(mensaje)
        self.codigo, self.mensaje = codigo, mensaje


def clasificar_noticia(texto: str) -> dict:
    """Devuelve {clase, probabilidad, probabilidades, modelo} o lanza ErrorHerramienta."""
    try:
        r = cliente.post("/predict", json={"texto": texto})
    except httpx.HTTPError as e:  # no conecta o pasa el timeout
        raise ErrorHerramienta("SERVICIO_NO_DISPONIBLE",
                               "No se pudo conectar con el servicio de predicción.") from e
    if r.status_code != 200:
        # La API del parcial responde {"error": {"codigo", "mensaje"}} (contrato C8).
        error = r.json().get("error", {}) if "json" in r.headers.get("content-type", "") else {}
        raise ErrorHerramienta(error.get("codigo", f"HTTP_{r.status_code}"),
                               error.get("mensaje", "El servicio de predicción respondió con error."))
    cuerpo = r.json()
    return {campo: cuerpo[campo] for campo in ("clase", "probabilidad", "probabilidades", "modelo")}
