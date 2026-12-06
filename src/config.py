"""Configuración central: lee params.yaml y expone constantes y rutas (contrato C1)."""

import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent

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
URL_PREDICCION = os.getenv("URL_PREDICCION", _AGENTE["url_prediccion"])
TIMEOUT_HERRAMIENTA = _AGENTE["timeout_segundos"]
MAX_LLAMADAS_LLM = _AGENTE["max_llamadas_llm"]
MAX_LLAMADAS_HERRAMIENTA = _AGENTE["max_llamadas_herramienta"]
UMBRAL_DUDOSO = _AGENTE["umbral_dudoso"]
SECCIONES_GUIA = _AGENTE["secciones_guia"]
SIMILITUD_MINIMA = _AGENTE["similitud_minima"]
RUTA_GUIA = RAIZ / "agente" / "guia" / "guia_verificacion.md"
RUTA_LOG_AGENTE = RAIZ / "logs" / "agente.jsonl"
