#!/usr/bin/env python3
"""Entrena y guarda el modelo operativo del despliegue.

Ajusta TF-IDF + regresión logística con todo TASS 2020 (el mismo escenario
de transferencia de la fase 3) y escribe el artefacto en ``models/``.

Uso, desde la raíz del repositorio:

    python scripts/deployment/exportar.py --data-dir data/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.despliegue.modelo import entrenar, guardar  # noqa: E402
from rockalparque.modelado.datos import cargar_dominio, cargar_tass, resumen  # noqa: E402
from rockalparque.modelado.metricas import metricas_clasificacion  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta el modelo de despliegue.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("models/sentimiento_logreg.joblib"),
    )
    parser.add_argument("--max-features", type=int, default=50_000)
    args = parser.parse_args()

    tass = cargar_tass(args.data_dir)
    print(resumen(tass, "TASS 2020"))
    clasificador = entrenar(tass, max_features=args.max_features)

    dominio = cargar_dominio(args.data_dir)
    pred = clasificador.pipeline.predict(dominio["texto"].tolist())
    metricas = metricas_clasificacion(dominio["polaridad"], pred)
    clasificador.metadata["evaluacion_dominio"] = {
        "n": metricas["n"],
        "accuracy": round(metricas["accuracy"], 4),
        "f1_macro": round(metricas["f1_macro"], 4),
        "nota": (
            "Transferencia: entrenado solo con TASS y evaluado en los 586 "
            "comentarios etiquetados de Rock al Parque. No se usaron esas "
            "etiquetas para ajustar el artefacto."
        ),
    }

    ruta = guardar(clasificador, args.salida)
    print(
        f"Modelo guardado en {ruta} "
        f"(vocabulario={clasificador.metadata['vocabulario']}, "
        f"F1 macro en dominio={clasificador.metadata['evaluacion_dominio']['f1_macro']})"
    )


if __name__ == "__main__":
    main()
