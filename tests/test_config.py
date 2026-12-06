"""Carga del archivo .env (src/config.py)."""

import os

from src.config import cargar_env


def test_cargar_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comentario\nCLAVE_A=uno\nCLAVE_B="dos"\n\nCLAVE_C=desde_archivo\n',
                   encoding="utf-8")
    for clave in ("CLAVE_A", "CLAVE_B"):
        monkeypatch.delenv(clave, raising=False)
    monkeypatch.setenv("CLAVE_C", "del_sistema")
    cargar_env(env)
    assert os.environ["CLAVE_A"] == "uno"
    assert os.environ["CLAVE_B"] == "dos"
    assert os.environ["CLAVE_C"] == "del_sistema"  # la variable real no se pisa


def test_sin_archivo_no_falla(tmp_path):
    cargar_env(tmp_path / "no_existe.env")
