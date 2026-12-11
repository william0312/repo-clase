#!/usr/bin/env python3
"""Extracción de características del corpus (TDSP, fase de modelamiento).

Genera dos representaciones del texto y una matriz TF-IDF lista para los
modelos lineales:

* ``texto_limpio``: normalización agresiva para TF-IDF + SVM/Regresión.
* ``texto_robertuito``: normalización mínima para el modelo Transformer.

Uso:
    python scripts/features/main.py --data-dir data/raw
    python scripts/features/main.py --data-dir data/raw --max-features 30000

Los artefactos se guardan en ``data/processed/`` (no versionados).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd  # noqa: E402

from rockalparque.modelado.datos import (  # noqa: E402
    cargar_corpus_completo,
    cargar_dominio,
    cargar_tass,
    resumen,
)
from rockalparque.modelado.caracteristicas import (  # noqa: E402
    limpiar_texto_svm,
    matriz_caracteristicas,
    normalizar_robertuito,
)


def transformar(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las dos representaciones del texto a un DataFrame."""
    df = df.copy()
    df["texto_limpio"] = df["texto"].map(limpiar_texto_svm)
    df["texto_robertuito"] = df["texto"].map(normalizar_robertuito)
    df["n_palabras"] = df["texto"].str.split().str.len()
    df["n_palabras_limpias"] = df["texto_limpio"].str.split().str.len()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extracción de características.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--salida", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-features", type=int, default=50_000)
    args = parser.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)

    print("Cargando corpus ...")
    tass = cargar_tass(args.data_dir)
    dominio = cargar_dominio(args.data_dir)
    completo = cargar_corpus_completo(args.data_dir)
    print(" ", resumen(tass, "TASS 2020"))
    print(" ", resumen(dominio, "Rock al Parque (etiquetado)"))
    print(f"  Rock al Parque (completo): {len(completo)} registros")

    print("\nTransformando texto ...")
    tass = transformar(tass)
    dominio = transformar(dominio)
    completo = transformar(completo.rename(columns={"Comentario": "texto"}))

    tass.to_csv(args.salida / "tass_features.csv", index=False)
    dominio.to_csv(args.salida / "dominio_features.csv", index=False)
    completo.to_csv(args.salida / "completo_features.csv", index=False)

    train = tass[tass["split"] == "train"]
    dev = tass[tass["split"] == "dev"]
    x_train, x_dev, vectorizador = matriz_caracteristicas(
        train["texto_limpio"].tolist(),
        dev["texto_limpio"].tolist(),
        max_features=args.max_features,
    )

    from scipy.sparse import save_npz

    save_npz(args.salida / "tfidf_train.npz", x_train)
    save_npz(args.salida / "tfidf_dev.npz", x_dev)

    densidad = x_train.nnz / (x_train.shape[0] * x_train.shape[1])
    print("\n=== Matriz TF-IDF (train) ===")
    print(f"  documentos: {x_train.shape[0]}")
    print(f"  características: {x_train.shape[1]}")
    print(f"  valores no nulos: {x_train.nnz} (densidad {densidad:.4%})")
    print(f"  vectorizador ajustado solo con train: {type(vectorizador).__name__}")

    print("\n=== Longitud del texto ===")
    print(
        f"  palabras por comentario: mediana {int(dominio['n_palabras'].median())}, "
        f"media {dominio['n_palabras'].mean():.1f}"
    )
    print(
        f"  tras limpieza: mediana {int(dominio['n_palabras_limpias'].median())}, "
        f"media {dominio['n_palabras_limpias'].mean():.1f}"
    )

    print(f"\nArtefactos guardados en: {args.salida.resolve()}")


if __name__ == "__main__":
    main()
