#!/usr/bin/env python3
"""Evaluación de aceptación y perfil de drift.

Carga los modelos ya guardados, los mide en los comentarios etiquetados de
Rock al Parque y compara la forma de los textos y de las predicciones entre
ediciones. La primera corrida guarda una referencia. Una corrida posterior
la usa para ver si un modelo nuevo, o un corpus nuevo, se alejó de esa foto.

Uso, desde la raíz del repositorio:

    python scripts/acceptance/evaluar.py
    python scripts/acceptance/evaluar.py \\
        --referencia reports/acceptance/referencia.json \\
        --robertuito models/robertuito_nuevo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.aceptacion.drift import comparar_corridas, drift_entre_ediciones  # noqa: E402
from rockalparque.aceptacion.evaluacion import (  # noqa: E402
    ADVERTENCIA_ROBERTUITO,
    NOTA_LOGREG,
    construir_corrida,
    corrida_publica,
    predecir_en_lotes,
)
from rockalparque.aceptacion.informe import informe_markdown  # noqa: E402
from rockalparque.despliegue.modelo import cargar  # noqa: E402


def _escribir(ruta: Path, contenido: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(contenido, encoding="utf-8")


def _json(ruta: Path, payload: dict) -> None:
    _escribir(ruta, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _cargar_corpus(ruta: Path):
    import pandas as pd

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No está el corpus en {ruta}. Genera data/processed con "
            "scripts/preprocessing/main.py."
        )
    df = pd.read_csv(ruta)
    df["Comentario"] = df["Comentario"].fillna("").astype(str)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación de aceptación y drift.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/processed/corpus_analitico.csv"),
    )
    parser.add_argument(
        "--logreg",
        type=Path,
        default=Path("models/sentimiento_logreg.joblib"),
    )
    parser.add_argument(
        "--robertuito",
        type=Path,
        default=Path("models/robertuito_entrenado"),
    )
    parser.add_argument("--salida", type=Path, default=Path("reports/acceptance"))
    parser.add_argument(
        "--referencia",
        type=Path,
        default=None,
        help="JSON de una corrida anterior. Si se omite, no hay comparación.",
    )
    parser.add_argument(
        "--actualizar-referencia",
        action="store_true",
        help="Pisa referencia.json con esta corrida.",
    )
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument(
        "--modelos",
        nargs="+",
        choices=["logreg", "robertuito"],
        default=["logreg", "robertuito"],
    )
    args = parser.parse_args()

    corpus = _cargar_corpus(args.corpus)
    textos = corpus["Comentario"].tolist()
    print(f"Corpus analítico: {len(corpus)} comentarios")

    cargados = {}
    if "logreg" in args.modelos:
        print(f"Cargando regresión logística desde {args.logreg}")
        cargados["tfidf-logreg-tass"] = (
            cargar(args.logreg),
            {"nota": NOTA_LOGREG, "advertencia": None},
        )
    if "robertuito" in args.modelos:
        print(f"Cargando RoBERTuito desde {args.robertuito}")
        cargados["robertuito"] = (
            cargar(args.robertuito),
            {"nota": "", "advertencia": ADVERTENCIA_ROBERTUITO},
        )

    predicciones = {}
    for nombre, (clasificador, meta) in cargados.items():
        print(f"Clasificando con {nombre}")
        pred, proba = predecir_en_lotes(clasificador, textos, tamano_lote=args.lote)
        predicciones[nombre] = {"pred": pred, "proba": proba, **meta}

    corrida = construir_corrida(corpus, predicciones)
    publica = corrida_publica(corrida)
    evaluacion = dict(publica)
    evaluacion["drift_temporal"] = drift_entre_ediciones(publica)

    if args.referencia is not None:
        if not args.referencia.is_file():
            raise FileNotFoundError(f"No está la referencia en {args.referencia}.")
        referencia = json.loads(args.referencia.read_text(encoding="utf-8"))
        evaluacion["comparacion"] = comparar_corridas(referencia, publica)
        print(
            "Comparación contra "
            f"{args.referencia}: PSI de etiquetas="
            f"{evaluacion['comparacion']['datos']['etiquetas_humanas']['psi']:.4f}"
        )

    args.salida.mkdir(parents=True, exist_ok=True)
    _json(args.salida / "evaluacion.json", evaluacion)
    _escribir(args.salida / "evaluacion.md", informe_markdown(evaluacion))

    destino_referencia = args.salida / "referencia.json"
    if args.actualizar_referencia or not destino_referencia.exists():
        _json(destino_referencia, publica)
        print(f"Referencia guardada en {destino_referencia.resolve()}")
    else:
        print(
            f"Se conserva la referencia existente en {destino_referencia.resolve()}. "
            "Pasa --actualizar-referencia para reemplazarla."
        )

    for nombre, modelo in publica["modelos"].items():
        metricas = modelo["metricas"]
        print(
            f"{nombre}: n={metricas['n']} exactitud={metricas['accuracy']:.4f} "
            f"F1 macro={metricas['f1_macro']:.4f}"
        )
    print(f"Informe: {(args.salida / 'evaluacion.md').resolve()}")


if __name__ == "__main__":
    main()
