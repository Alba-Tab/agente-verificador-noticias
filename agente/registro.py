"""Registro del agente: una línea JSON por solicitud en logs/agente.jsonl.

Guarda la ruta elegida, las herramientas ejecutadas con su resultado o error, la consulta,
las secciones citadas, los errores y cuántas veces se llamó al LLM.
"""

import json
from datetime import datetime

from src.config import RUTA_LOG_AGENTE


def guardar(traza: dict, ruta=None) -> None:
    ruta = ruta or RUTA_LOG_AGENTE
    ruta.parent.mkdir(parents=True, exist_ok=True)
    linea = {"fecha": datetime.now().isoformat(timespec="seconds"), **traza}
    with open(ruta, "a", encoding="utf-8") as f:
        f.write(json.dumps(linea, ensure_ascii=False) + "\n")
