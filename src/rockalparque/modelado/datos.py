"""Utilidades de carga de datos del proyecto Rock al Parque."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ETIQUETAS = ["N", "NEU", "P"]
COLUMNA_TEXTO = "texto"
COLUMNA_ETIQUETA = "polaridad"


def cargar_corpus_completo(data_dir: Path) -> pd.DataFrame:
    """Carga el corpus completo de comentarios (2.706 filas)."""
    return pd.read_excel(Path(data_dir) / "dataframe_df.xlsx")


def cargar_corpus_etiquetado(data_dir: Path) -> pd.DataFrame:
    """Carga la muestra etiquetada a mano y normaliza nombres de columnas."""
    df = pd.read_excel(Path(data_dir) / "Con_etiqueta.xlsx")
    df = df.rename(columns={"Comentario": COLUMNA_TEXTO, "categoria": COLUMNA_ETIQUETA})
    df[COLUMNA_TEXTO] = df[COLUMNA_TEXTO].fillna("").astype(str)
    for col in ("Fecha_Video", "Fecha_Comentario"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
    return df


def cargar_corpus_sin_etiqueta(data_dir: Path) -> pd.DataFrame:
    """Carga los comentarios sin etiqueta humana."""
    df = pd.read_excel(Path(data_dir) / "Sin_etiqueta.xlsx")
    return df.rename(columns={"Comentario": COLUMNA_TEXTO})


def cargar_tass(data_dir: Path) -> pd.DataFrame:
    """Consolida los TSV de TASS 2020 (train y dev) en un solo DataFrame."""
    base = Path(data_dir) / "tass"
    archivos = sorted(base.glob("*/*.tsv"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron TSV de TASS en {base}. "
            "Ejecuta scripts/data_acquisition/main.py primero."
        )

    partes = []
    for tsv in archivos:
        df = pd.read_csv(
            tsv,
            sep="\t",
            header=None,
            names=["id", COLUMNA_TEXTO, COLUMNA_ETIQUETA],
            dtype={"id": str},
            encoding="utf-8",
        )
        df["split"] = tsv.parent.name
        df["pais"] = tsv.stem
        partes.append(df)

    df = pd.concat(partes, ignore_index=True)
    df[COLUMNA_TEXTO] = df[COLUMNA_TEXTO].astype(str)
    df = df[df[COLUMNA_ETIQUETA].isin(ETIQUETAS)].reset_index(drop=True)
    return df


def cargar_dominio(data_dir: Path) -> pd.DataFrame:
    """Devuelve el corpus etiquetado del dominio con solo texto y etiqueta."""
    df = cargar_corpus_etiquetado(data_dir)
    return df[[COLUMNA_TEXTO, COLUMNA_ETIQUETA, "Año_Edición"]].copy()


def resumen(df: pd.DataFrame, nombre: str) -> str:
    """Devuelve una línea con el tamaño y la distribución de etiquetas."""
    conteo = df[COLUMNA_ETIQUETA].value_counts().reindex(ETIQUETAS).fillna(0).astype(int)
    detalle = ", ".join(f"{k}={v}" for k, v in conteo.items())
    return f"{nombre}: {len(df)} registros ({detalle})"
