"""Configuración central: lee params.yaml y expone constantes y rutas (contrato C1)."""

import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent


def cargar_env(ruta: Path) -> None:
    """Pasa las líneas CLAVE=valor de un archivo .env a las variables de entorno.

    No pisa una variable que ya exista: en un despliegue manda la variable real del servidor.
    """
    if not ruta.exists():
        return
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            clave, valor = linea.split("=", 1)
            os.environ.setdefault(clave.strip(), valor.strip().strip("\"'"))


cargar_env(RAIZ / ".env")  # secretos locales (OPENROUTER_API_KEY); .env no se sube al repo

with open(RAIZ / "params.yaml", encoding="utf-8") as f:
    PARAMS = yaml.safe_load(f)

SEED = PARAMS["seed"]
ETIQUETAS = PARAMS["labels"]

RUTA_DATOS_RAW = RAIZ / PARAMS["data"]["raw_dir"]
RUTA_DATOS_PROCESADOS = RAIZ / PARAMS["data"]["processed_path"]
TEST_SIZE = PARAMS["data"]["test_size"]

RUTA_MODELOS = RAIZ / "models"
RUTA_MODELO = RUTA_MODELOS / "modelo_produccion.joblib"
RUTA_METRICAS = RUTA_MODELOS / "metricas.json"

LONGITUD_MAX_TEXTO = PARAMS["api"]["max_chars"]
MIN_PALABRAS_TEXTO = PARAMS["api"]["min_palabras"]
MAX_TEXTOS_LOTE = PARAMS["api"]["max_textos_lote"]

# Agente del proyecto final (params.yaml -> agente)
_AGENTE = PARAMS["agente"]
MODELO_AGENTE = _AGENTE["modelo"]
URL_LLM = _AGENTE["url_llm"]
TIMEOUT_LLM = _AGENTE["timeout_llm_segundos"]
ESFUERZO_LLM = _AGENTE["esfuerzo_llm"]
MAX_CHARS_NOTICIA_LLM = _AGENTE["max_chars_noticia_llm"]
MAX_CHARS_REGISTRO = _AGENTE["max_chars_registro"]
URL_PREDICCION = os.getenv("URL_PREDICCION", _AGENTE["url_prediccion"])
TIMEOUT_HERRAMIENTA = _AGENTE["timeout_segundos"]
MAX_LLAMADAS_LLM = _AGENTE["max_llamadas_llm"]
MAX_LLAMADAS_HERRAMIENTA = _AGENTE["max_llamadas_herramienta"]
UMBRAL_DUDOSO = _AGENTE["umbral_dudoso"]
SECCIONES_GUIA = _AGENTE["secciones_guia"]
SIMILITUD_MINIMA = _AGENTE["similitud_minima"]
RUTA_GUIA = RAIZ / "agente" / "guia" / "guia_verificacion.md"
RUTA_LOG_AGENTE = RAIZ / "logs" / "agente.jsonl"
