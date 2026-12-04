"""Normalización de texto compartida por el corpus de YouTube y por TASS."""

from __future__ import annotations

import re
from html import unescape

import pandas as pd

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ESPACIOS = re.compile(r"\s+")
_MENCION = re.compile(r"@\w+")
_NO_TFIDF = re.compile(r"[^0-9a-záéíóúüñ\s]", re.IGNORECASE)
_EMOJI = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]"
)


def normalizar_texto(valor) -> str:
    """Decodifica HTML, quita espacios raros y colapsa blancos. Conserva mayúsculas."""
    if valor is None:
        return ""
    try:
        if pd.isna(valor):
            return ""
    except TypeError:
        pass
    texto = unescape(str(valor))
    texto = texto.replace("\xa0", " ").replace("\u200b", "")
    return _ESPACIOS.sub(" ", texto).strip()


def quitar_urls(texto: str) -> str:
    """Elimina URLs y deja el resto del comentario, menciones y hashtags incluidos."""
    return _ESPACIOS.sub(" ", _URL.sub(" ", texto)).strip()


def texto_para_tfidf(texto: str) -> str:
    """Versión en minúsculas, sin menciones ni puntuación, para la línea base TF-IDF."""
    texto = texto.lower()
    texto = _MENCION.sub(" ", texto)
    texto = texto.replace("#", " ")
    texto = _NO_TFIDF.sub(" ", texto)
    return _ESPACIOS.sub(" ", texto).strip()


def contar_emojis(texto: str) -> int:
    return len(_EMOJI.findall(texto or ""))


def ratio_mayusculas(texto: str) -> float:
    letras = [c for c in texto if c.isalpha()]
    if not letras:
        return 0.0
    return sum(c.isupper() for c in letras) / len(letras)
