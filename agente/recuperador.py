"""Recuperador de la guía (la parte de búsqueda del RAG).

Divide guia_verificacion.md en secciones "## " y devuelve las más parecidas a una consulta
con TF-IDF y similitud coseno: la misma técnica que el clasificador, sin modelos nuevos.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import RUTA_GUIA, SECCIONES_GUIA, SIMILITUD_MINIMA
from src.nlp.stopwords import obtener_stopwords


def cargar_secciones(ruta=RUTA_GUIA) -> list[dict]:
    """[{titulo, texto}, ...] en el orden de la guía. Lo anterior al primer "## " se ignora."""
    secciones = []
    for bloque in ruta.read_text(encoding="utf-8").split("\n## ")[1:]:
        titulo, _, texto = bloque.partition("\n")
        secciones.append({"titulo": titulo.strip(), "texto": texto.strip()})
    return secciones


SECCIONES = cargar_secciones()
# strip_accents: "información" e "informacion" cuentan igual; las stop words ya vienen sin tildes.
_vectorizador = TfidfVectorizer(strip_accents="unicode", stop_words=sorted(obtener_stopwords()))
# El título va dos veces: pesa más que una palabra suelta del cuerpo.
_matriz = _vectorizador.fit_transform(
    [f"{s['titulo']} {s['titulo']} {s['texto']}" for s in SECCIONES])


def buscar(consulta: str, k: int = SECCIONES_GUIA, minimo: float = SIMILITUD_MINIMA) -> list[dict]:
    """Las k secciones más parecidas a la consulta, solo si superan la similitud mínima."""
    similitudes = cosine_similarity(_vectorizador.transform([consulta]), _matriz)[0]
    mejores = similitudes.argsort()[::-1][:k]
    return [{**SECCIONES[i], "similitud": round(float(similitudes[i]), 3)}
            for i in mejores if similitudes[i] >= minimo]
