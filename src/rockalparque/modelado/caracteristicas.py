"""Extracción de características para los modelos de sentimiento.

Dos representaciones con preprocesamiento diferenciado:

* ``limpiar_texto_svm``: normalización agresiva (minúsculas, sin URL, menciones
  ni signos, stopwords fuera) para TF-IDF + modelos lineales.
* ``normalizar_robertuito``: normalización mínima que conserva acentos,
  puntuación y emojis, coherente con el preentrenamiento de RoBERTuito.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS_ES = frozenset(
    """
    de la que el en y a los del se las por un para con no una su al lo como
    mas pero sus le ya o este si porque esta entre cuando muy sin sobre tambien
    me hasta hay donde quien desde todo nos durante todos uno les ni contra
    otros ese eso ante ellos e esto mi antes algunos unos yo otro otras otra
    tanto esa estos mucho quienes nada muchos cual poco ella estar estas
    algunas algo nosotros tu te ti tus ellas nosotras vosotros os mio mia
    mios mias tuyo tuya suyo suya nuestro nuestra nuestros nuestras esos esas
    estoy estas esta estamos estan estare estara estaba estuve estando estado
    he has ha hemos han habria habia hubo habiendo habido soy eres es somos
    son sea sere sera seria era fui fue fueron siendo sido tengo tienes tiene
    tenemos tienen tendre tendra tendria tenia tuve tuvo teniendo tenido
    """.split()
)

_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_MENCION = re.compile(r"@\w+")
_RE_HASHTAG = re.compile(r"#(\w+)")
_RE_ESPACIOS = re.compile(r"\s+")
_RE_REPETIDOS = re.compile(r"(.)\1{2,}")
_RE_NO_ALFABETICO = re.compile(r"[^a-záéíóúüñ\s]")
_RE_EMOJI = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]+"
)


def limpiar_texto_svm(texto: str) -> str:
    """Normaliza un comentario para la representación TF-IDF.

    Pasos: minúsculas, quita URL/menciones/hashtags, conserva solo letras y
    espacios, colapsa espacios y elimina stopwords y palabras de 1-2 letras.
    """
    if not isinstance(texto, str):
        return ""

    t = texto.lower()
    t = _RE_URL.sub(" ", t)
    t = _RE_MENCION.sub(" ", t)
    t = _RE_HASHTAG.sub(r"\1", t)
    t = unicodedata.normalize("NFC", t)
    t = _RE_NO_ALFABETICO.sub(" ", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()

    palabras = [p for p in t.split() if p not in STOPWORDS_ES and len(p) > 2]
    return " ".join(palabras)


def normalizar_robertuito(texto: str) -> str:
    """Normalización mínima inspirada en Pérez et al. (2022).

    Conserva acentos, puntuación y emojis; reduce repeticiones a tres
    caracteres y homogeniza menciones y hashtags.
    """
    if not isinstance(texto, str):
        return ""

    t = texto.lower().strip()
    t = _RE_URL.sub(" ", t)
    t = _RE_MENCION.sub("@usuario", t)
    t = _RE_HASHTAG.sub(r"\1", t)
    t = _RE_REPETIDOS.sub(r"\1\1\1", t)
    t = _RE_ESPACIOS.sub(" ", t).strip()
    return t


def contar_emojis(texto: str) -> int:
    """Cuenta secuencias de emojis presentes en el texto."""
    return len(_RE_EMOJI.findall(texto or ""))


def construir_vectorizador(
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
):
    """Devuelve un TfidfVectorizer configurado para el corpus del proyecto."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        strip_accents=None,
        lowercase=False,  # el texto ya viene normalizado
    )


def matriz_caracteristicas(
    textos_train: list[str],
    textos_test: list[str],
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
):
    """Ajusta el vectorizador en train y transforma train y test.

    El ajuste se hace solo con el conjunto de entrenamiento para evitar fuga
    de información.
    """
    vectorizador = construir_vectorizador(max_features, ngram_range, min_df)
    x_train = vectorizador.fit_transform(textos_train)
    x_test = vectorizador.transform(textos_test)
    return x_train, x_test, vectorizador
