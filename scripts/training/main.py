#!/usr/bin/env python3
"""Modelamiento y evaluación (TDSP, fase de modelamiento).

Entrena los modelos base sobre TASS 2020 y mide su transferencia al dominio de
Rock al Parque. Los resultados se guardan como JSON y como tabla Markdown en
``reports/metrics/``.

Uso:
    python scripts/training/main.py --data-dir data/raw
    python scripts/training/main.py --eval dominio --modelos dummy svm logreg nb
    python scripts/training/main.py --eval ambos --salida reports/metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.modelado.datos import (  # noqa: E402
    cargar_dominio,
    cargar_tass,
    resumen,
)
from rockalparque.modelado.metricas import tabla_markdown  # noqa: E402
from rockalparque.modelado.entrenamiento import correr_experimento  # noqa: E402

MODELOS_POR_DEFECTO = ["dummy", "svm", "logreg", "nb"]


def escenario_tass(tass):
    """Partición temporal de TASS: train contra dev."""
    train = tass[tass["split"] == "train"].reset_index(drop=True)
    test = tass[tass["split"] == "dev"].reset_index(drop=True)
    return train, test


def escenario_dominio(tass, dominio):
    """Transferencia de dominio: entrena con TASS y evalúa en Rock al Parque."""
    train = tass.reset_index(drop=True)
    test = dominio.reset_index(drop=True)
    return train, test


def guardar(resultados: list[dict], salida: Path, nombre: str) -> None:
    """Guarda resultados en JSON y una tabla Markdown."""
    salida.mkdir(parents=True, exist_ok=True)
    (salida / f"{nombre}.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (salida / f"{nombre}.md").write_text(tabla_markdown(resultados), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento y evaluación de modelos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--salida", type=Path, default=Path("reports/metrics"))
    parser.add_argument("--eval", choices=["tass", "dominio", "ambos"], default="ambos")
    parser.add_argument("--modelos", nargs="+", default=MODELOS_POR_DEFECTO)
    parser.add_argument("--max-features", type=int, default=50_000)
    args = parser.parse_args()

    tass = cargar_tass(args.data_dir)
    print(resumen(tass, "TASS 2020"))

    if args.eval in ("tass", "ambos"):
        train, test = escenario_tass(tass)
        print(f"\n=== Escenario TASS (train={len(train)} / test={len(test)}) ===")
        resultados = correr_experimento(
            train, test, args.modelos, max_features=args.max_features
        )
        print("\n" + tabla_markdown(resultados))
        guardar(resultados, args.salida, "tass")

    if args.eval in ("dominio", "ambos"):
        dominio = cargar_dominio(args.data_dir)
        print(f"\n{resumen(dominio, 'Dominio Rock al Parque')}")
        train, test = escenario_dominio(tass, dominio)
        print(f"\n=== Escenario dominio (train={len(train)} / test={len(test)}) ===")
        resultados = correr_experimento(
            train, test, args.modelos, max_features=args.max_features
        )
        print("\n" + tabla_markdown(resultados))
        guardar(resultados, args.salida, "dominio")

    print(f"\nResultados guardados en: {args.salida.resolve()}")


if __name__ == "__main__":
    main()
