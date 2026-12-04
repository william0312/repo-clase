"""Limpieza del corpus de YouTube y de TASS 2020.

El corpus analítico es la partición ya congelada (muestra etiquetada ∪
comentarios sin etiqueta). Esos archivos son el marco de anotación del
proyecto. Los comentarios del corpus completo que quedaron fuera se
conservan en un archivo aparte para documentar la cobertura; no se
imputan ni se descartan en silencio.

Sobre la partición se aplican tres exclusiones, en este orden:

1. Texto vacío después de normalizar.
2. Comentario que solo contenía una URL.
3. Repetición del mismo video, autor y texto dentro de una ventana de
   cinco minutos. Se conserva la publicación más antigua.

Las URL se retiran del texto y se conservan menciones y hashtags. Una
repetición idéntica por fuera de esa ventana se marca y se conserva.
"""

from __future__ import annotations

import pandas as pd

from rockalparque.texto import (
    contar_emojis,
    normalizar_texto,
    quitar_urls,
    ratio_mayusculas,
    texto_para_tfidf,
)

VENTANA_REPETICION = pd.Timedelta(minutes=5)


def detectar_idioma(texto: str, minimo: int = 25) -> str:
    """Idioma con langdetect. Los textos cortos quedan como indeterminados."""
    from langdetect import DetectorFactory, detect
    from langdetect.lang_detect_exception import LangDetectException

    limpio = (texto or "").strip()
    if len(limpio) < minimo:
        return "indeterminado"
    DetectorFactory.seed = 0
    try:
        return detect(limpio)
    except LangDetectException:
        return "indeterminado"


def _enriquecer(df: pd.DataFrame) -> pd.DataFrame:
    original = df["Comentario"].map(normalizar_texto)
    sin_url = original.map(quitar_urls)
    df = df.copy()
    df["texto_normalizado"] = sin_url
    df["texto_tfidf"] = sin_url.map(texto_para_tfidf)
    df["tenia_url"] = original.str.contains(r"https?://|www\.", case=False, regex=True)
    df["n_caracteres"] = sin_url.str.len()
    df["n_palabras"] = sin_url.str.split().map(len)
    df["n_emojis"] = original.map(contar_emojis)
    df["n_exclamaciones"] = original.map(lambda t: t.count("!") + t.count("¡"))
    df["n_interrogaciones"] = original.map(lambda t: t.count("?") + t.count("¿"))
    df["n_menciones"] = original.str.count(r"@\w+")
    df["n_hashtags"] = original.str.count(r"#\w+")
    df["ratio_mayusculas"] = sin_url.map(ratio_mayusculas)
    df["solo_simbolos"] = sin_url.map(lambda t: t != "" and not any(c.isalpha() for c in t))
    return df


def mascara_repeticiones(df: pd.DataFrame, ventana: pd.Timedelta = VENTANA_REPETICION):
    """Marca la copia posterior de un mismo video, autor y texto.

    Devuelve dos series alineadas con ``df``: repetición dentro de la
    ventana y repetición posterior a la ventana.
    """
    orden = df.sort_values(
        ["Video_ID", "Autor", "texto_normalizado", "Fecha_Comentario", "Comentario_ID"]
    )
    delta = orden.groupby(["Video_ID", "Autor", "texto_normalizado"], sort=False)[
        "Fecha_Comentario"
    ].diff()
    cercana = (delta.notna() & (delta <= ventana)).reindex(df.index).fillna(False)
    tardia = (delta.notna() & (delta > ventana)).reindex(df.index).fillna(False)
    return cercana.astype(bool), tardia.astype(bool)


def preprocesar_youtube(
    completo: pd.DataFrame,
    etiquetado: pd.DataFrame,
    sin_etiqueta: pd.DataFrame,
    detectar: bool = True,
) -> dict[str, pd.DataFrame]:
    """Une la partición congelada con el corpus completo y limpia el texto."""
    etiquetas = etiquetado[["Comentario_ID", "categoria"]].drop_duplicates("Comentario_ID")
    idiomas = sin_etiqueta[["Comentario_ID", "Idioma_Detectado"]].drop_duplicates("Comentario_ID")

    base = completo.merge(etiquetas, on="Comentario_ID", how="left")
    base = base.merge(idiomas, on="Comentario_ID", how="left")
    base["fuente_etiqueta"] = "fuera_de_particion"
    base.loc[base["Comentario_ID"].isin(idiomas["Comentario_ID"]), "fuente_etiqueta"] = "sin_etiqueta"
    base.loc[base["Comentario_ID"].isin(etiquetas["Comentario_ID"]), "fuente_etiqueta"] = "humana"
    base = _enriquecer(base)

    fuera = base[base["fuente_etiqueta"].eq("fuera_de_particion")].copy()
    trabajo = base[base["fuente_etiqueta"].ne("fuera_de_particion")].copy()

    vacio = trabajo["texto_normalizado"].eq("") & ~trabajo["tenia_url"]
    solo_url = trabajo["texto_normalizado"].eq("") & trabajo["tenia_url"]
    candidatos = trabajo[~vacio & ~solo_url].copy()
    repetido, tardio = mascara_repeticiones(candidatos)
    candidatos["repeticion_tardia"] = tardio

    exclusiones = pd.concat(
        [
            trabajo.loc[vacio, ["Comentario_ID"]].assign(motivo="texto_vacio"),
            trabajo.loc[solo_url, ["Comentario_ID"]].assign(motivo="solo_url"),
            candidatos.loc[repetido, ["Comentario_ID"]].assign(motivo="repeticion_5min"),
        ],
        ignore_index=True,
    )
    analitico = candidatos.loc[~repetido].copy()
    analitico = analitico.sort_values(
        ["Año_Edición", "Fecha_Comentario", "Comentario_ID"]
    ).reset_index(drop=True)

    if detectar:
        fuera["idioma"] = fuera["texto_normalizado"].map(detectar_idioma)
        analitico["idioma"] = analitico["texto_normalizado"].map(detectar_idioma)
    else:
        fuera["idioma"] = "no_calculado"
        analitico["idioma"] = "no_calculado"

    columnas = [
        "Comentario_ID", "Año_Edición", "Video_ID", "Video", "Fecha_Video",
        "Fecha_Comentario", "Autor", "Likes", "Comentario", "texto_normalizado",
        "texto_tfidf", "categoria", "fuente_etiqueta", "Idioma_Detectado", "idioma",
        "n_caracteres", "n_palabras", "n_emojis", "n_exclamaciones", "n_interrogaciones",
        "n_menciones", "n_hashtags", "tenia_url", "ratio_mayusculas", "solo_simbolos",
        "repeticion_tardia",
    ]
    return {
        "analitico": analitico[columnas],
        "fuera_de_particion": fuera.reset_index(drop=True),
        "exclusiones": exclusiones,
    }


def resolver_duplicados_tass(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Conserva un texto por id y deja la copia de train si también está en dev.

    Dos textos distintos con el mismo id se conservan ambos: el id está
    reutilizado y no hay forma de saber cuál sobra. Si el mismo texto está
    en train y en dev, sale la fila de dev, que si no filtraría la evaluación.
    """
    orden = df["split"].map({"train": 0, "dev": 1}).fillna(9)
    trabajo = df.assign(_orden=orden).sort_values(["id", "_orden"])
    conservar = pd.Series(True, index=df.index)
    conflictos = []
    vistos: dict[str, str] = {}
    for idx, fila in trabajo.iterrows():
        clave = f"{fila['id']}::{fila['texto_normalizado']}"
        if clave in vistos:
            conservar.loc[idx] = False
            if vistos[clave] != fila["polaridad"]:
                conflictos.append(
                    {
                        "id": fila["id"],
                        "polaridad_conservada": vistos[clave],
                        "polaridad_descartada": fila["polaridad"],
                        "split_descartado": fila["split"],
                    }
                )
        else:
            vistos[clave] = fila["polaridad"]
    return conservar, pd.DataFrame(conflictos)


def preprocesar_tass(tass: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = tass.copy()
    df["texto_original"] = df["texto"].map(normalizar_texto)
    df["texto_normalizado"] = df["texto_original"].map(quitar_urls)
    df["texto_tfidf"] = df["texto_normalizado"].map(texto_para_tfidf)
    vacio = df["texto_normalizado"].eq("")
    utiles = df.loc[~vacio].copy()
    conservar, conflictos = resolver_duplicados_tass(utiles)
    limpio = utiles.loc[conservar].copy()
    limpio["id_colision"] = limpio["id"].duplicated(keep=False)
    limpio = limpio.drop(columns=[c for c in limpio.columns if c.startswith("_")], errors="ignore")
    limpio = limpio.sort_values(["split", "pais", "id"]).reset_index(drop=True)

    exclusiones = pd.concat(
        [
            df.loc[vacio, ["id", "split", "pais"]].assign(motivo="texto_vacio"),
            utiles.loc[~conservar, ["id", "split", "pais"]].assign(motivo="id_texto_duplicado"),
        ],
        ignore_index=True,
    )
    columnas = [
        "id", "texto", "texto_normalizado", "texto_tfidf", "polaridad",
        "split", "pais", "id_colision",
    ]
    return {"tass": limpio[columnas], "exclusiones": exclusiones, "conflictos": conflictos}
