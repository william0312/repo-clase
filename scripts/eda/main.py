#!/usr/bin/env python3
"""Análisis exploratorio del corpus analítico y de TASS 2020.

Lee los CSV producidos por scripts/preprocessing/main.py, calcula los
estadísticos y guarda las figuras del reporte.

Uso, desde la raíz del repositorio:

    python scripts/eda/main.py

Requiere: pandas, matplotlib, seaborn, scikit-learn y scipy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.explorar import generar, guardar_json  # noqa: E402


def _leer(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        sys.exit(f"No está {ruta}. Corre primero scripts/preprocessing/main.py.")
    df = pd.read_csv(ruta)
    for columna in ("Fecha_Video", "Fecha_Comentario"):
        if columna in df.columns:
            df[columna] = pd.to_datetime(df[columna])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera estadísticas y figuras del análisis exploratorio.")
    parser.add_argument("--in-dir", type=Path, default=RAIZ / "data" / "processed")
    parser.add_argument("--fig-dir", type=Path, default=RAIZ / "docs" / "data" / "figures")
    args = parser.parse_args()

    corpus = _leer(args.in_dir / "corpus_analitico.csv")
    tass = _leer(args.in_dir / "tass.csv")
    fuera = _leer(args.in_dir / "fuera_de_particion.csv")

    resumen = generar(corpus, tass, fuera, args.fig_dir)
    destino = args.in_dir / "resumen_exploratorio.json"
    guardar_json(resumen, destino)
    print(f"Corpus analítico: {resumen['n_analitico']} | TASS: {resumen['tass_n']}")
    print(f"Figuras en {args.fig_dir.resolve()}")
    print(f"Resumen en {destino.resolve()}")


if __name__ == "__main__":
    main()
