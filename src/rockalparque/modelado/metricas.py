"""Métricas de evaluación para clasificación multiclase."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ETIQUETAS = ["N", "NEU", "P"]


def metricas_clasificacion(y_true, y_pred, etiquetas=ETIQUETAS) -> dict:
    """Calcula métricas globales y por clase.

    Se reporta F1 macro como métrica principal porque las clases están
    desbalanceadas (P es mayoritaria) y el F1 macro penaliza por igual a las
    tres categorías.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    por_clase = f1_score(
        y_true, y_pred, labels=list(etiquetas), average=None, zero_division=0
    )
    soporte = [int((y_true == et).sum()) for et in etiquetas]

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_por_clase": {et: float(v) for et, v in zip(etiquetas, por_clase)},
        "soporte": dict(zip(etiquetas, soporte)),
        "matriz_confusion": confusion_matrix(
            y_true, y_pred, labels=list(etiquetas)
        ).tolist(),
    }


def tabla_markdown(resultados: list[dict]) -> str:
    """Convierte una lista de resultados en una tabla Markdown."""
    encabezado = (
        "| Modelo | Exactitud | F1 macro | F1 ponderado | F1 N | F1 NEU | F1 P |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    filas = []
    for r in resultados:
        c = r["metricas"]["f1_por_clase"]
        filas.append(
            f"| {r['modelo']} | {r['metricas']['accuracy']:.4f} | "
            f"{r['metricas']['f1_macro']:.4f} | {r['metricas']['f1_weighted']:.4f} | "
            f"{c['N']:.4f} | {c['NEU']:.4f} | {c['P']:.4f} |"
        )
    return encabezado + "\n".join(filas)
