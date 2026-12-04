#!/usr/bin/env python3
"""Limpieza del corpus de YouTube y de TASS 2020.

Deja el corpus analítico listo para el análisis exploratorio.

Uso, desde la raíz del repositorio:

    python scripts/preprocessing/main.py
    python scripts/preprocessing/main.py --data-dir data/raw --out-dir data/processed

Requiere: pandas, openpyxl y langdetect.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.cargar import (  # noqa: E402
    cargar_corpus_completo,
    cargar_etiquetado,
    cargar_sin_etiqueta,
    cargar_tass,
)
from rockalparque.preprocesar import preprocesar_tass, preprocesar_youtube  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocesa los corpus congelados del proyecto.")
    parser.add_argument("--data-dir", type=Path, default=RAIZ / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=RAIZ / "data" / "processed")
    parser.add_argument(
        "--sin-idioma",
        action="store_true",
        help="No corre langdetect. Útil para pruebas; el reporte de idioma queda vacío.",
    )
    args = parser.parse_args()

    if not (args.data_dir / "dataframe_df.xlsx").exists():
        sys.exit(
            f"No está {args.data_dir / 'dataframe_df.xlsx'}. "
            "Descárgalo con scripts/data_acquisition/main.py."
        )

    print("[carga] corpus de YouTube y TASS")
    youtube = preprocesar_youtube(
        cargar_corpus_completo(args.data_dir),
        cargar_etiquetado(args.data_dir),
        cargar_sin_etiqueta(args.data_dir),
        detectar=not args.sin_idioma,
    )
    tass = preprocesar_tass(cargar_tass(args.data_dir))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    youtube["analitico"].to_csv(args.out_dir / "corpus_analitico.csv", index=False)
    youtube["fuera_de_particion"].to_csv(args.out_dir / "fuera_de_particion.csv", index=False)
    youtube["exclusiones"].to_csv(args.out_dir / "exclusiones_youtube.csv", index=False)
    tass["tass"].to_csv(args.out_dir / "tass.csv", index=False)
    tass["exclusiones"].to_csv(args.out_dir / "exclusiones_tass.csv", index=False)
    tass["conflictos"].to_csv(args.out_dir / "conflictos_tass.csv", index=False)

    analitico = youtube["analitico"]
    print(f"[youtube] analítico: {len(analitico)} comentarios")
    print(f"  con etiqueta humana: {(analitico['fuente_etiqueta'] == 'humana').sum()}")
    print(f"  sin etiqueta: {(analitico['fuente_etiqueta'] == 'sin_etiqueta').sum()}")
    print(f"  fuera de la partición: {len(youtube['fuera_de_particion'])}")
    print("  exclusiones:")
    print(youtube["exclusiones"]["motivo"].value_counts().to_string() or "  (ninguna)")
    print(f"[tass] {len(tass['tass'])} tuits; exclusiones: {len(tass['exclusiones'])}")
    if len(tass["conflictos"]):
        print(f"  conflictos de etiqueta en ids repetidos: {len(tass['conflictos'])}")
    print(f"\nArchivos en {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
