"""Carga de los corpus congelados en ``data/raw``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def cargar_corpus_completo(data_dir: Path) -> pd.DataFrame:
    """Corpus de YouTube con fechas nativas (``dataframe_df.xlsx``)."""
    ruta = data_dir / "dataframe_df.xlsx"
    df = pd.read_excel(ruta)
    df["Comentario_ID"] = df["Comentario_ID"].astype(str)
    return df


def cargar_etiquetado(data_dir: Path) -> pd.DataFrame:
    """Muestra con polaridad humana. Las fechas de esta hoja vienen enmascaradas."""
    df = pd.read_excel(data_dir / "Con_etiqueta.xlsx")
    df["Comentario_ID"] = df["Comentario_ID"].astype(str)
    return df


def cargar_sin_etiqueta(data_dir: Path) -> pd.DataFrame:
    df = pd.read_excel(data_dir / "Sin_etiqueta.xlsx")
    df["Comentario_ID"] = df["Comentario_ID"].astype(str)
    return df


def cargar_tass(data_dir: Path) -> pd.DataFrame:
    """Consolida los TSV de TASS 2020: id, texto, polaridad, split y país."""
    base = data_dir / "tass"
    registros = []
    for tsv in sorted(base.glob("*/*.tsv")):
        df = pd.read_csv(
            tsv,
            sep="\t",
            header=None,
            names=["id", "texto", "polaridad"],
            dtype={"id": str},
            encoding="utf-8",
        )
        df["split"] = tsv.parent.name
        df["pais"] = tsv.stem
        registros.append(df)
    if not registros:
        raise FileNotFoundError(f"No hay TSV de TASS en {base}")
    return pd.concat(registros, ignore_index=True)
