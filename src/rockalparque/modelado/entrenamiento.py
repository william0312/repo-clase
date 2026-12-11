"""Entrenamiento y evaluación de los modelos de sentimiento."""

from __future__ import annotations

import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from rockalparque.modelado.metricas import metricas_clasificacion
from rockalparque.modelado.caracteristicas import (
    limpiar_texto_svm,
    matriz_caracteristicas,
)


def construir_modelo(nombre: str):
    """Devuelve un estimador sin entrenar según su nombre."""
    if nombre == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if nombre == "svm":
        return LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=42)
    if nombre == "logreg":
        return LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=42
        )
    if nombre == "nb":
        return ComplementNB()
    raise ValueError(f"Modelo desconocido: {nombre}")


def preparar_textos(df: pd.DataFrame, columna: str = "texto") -> list[str]:
    """Aplica la limpieza de la representación TF-IDF."""
    return [limpiar_texto_svm(t) for t in df[columna].tolist()]


def entrenar_evaluar(
    nombre: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    max_features: int = 50_000,
) -> dict:
    """Entrena un modelo y calcula sus métricas sobre el conjunto de prueba."""
    x_train_txt = preparar_textos(df_train)
    x_test_txt = preparar_textos(df_test)

    x_train, x_test, vectorizador = matriz_caracteristicas(
        x_train_txt, x_test_txt, max_features=max_features
    )

    modelo = construir_modelo(nombre)
    inicio = time.perf_counter()
    modelo.fit(x_train, df_train["polaridad"])
    duracion = time.perf_counter() - inicio

    y_pred = modelo.predict(x_test)
    metricas = metricas_clasificacion(df_test["polaridad"], y_pred)

    auc = None
    if hasattr(modelo, "predict_proba"):
        try:
            from sklearn.metrics import roc_auc_score
            from sklearn.preprocessing import LabelBinarizer

            lb = LabelBinarizer().fit(df_train["polaridad"])
            proba = modelo.predict_proba(x_test)
            auc = float(
                roc_auc_score(
                    lb.transform(df_test["polaridad"]),
                    proba,
                    average="macro",
                    multi_class="ovr",
                )
            )
        except Exception:  # pragma: no cover - depende del estimador
            auc = None

    return {
        "modelo": nombre,
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "vocabulario": int(len(vectorizador.vocabulary_)),
        "segundos": round(duracion, 2),
        "roc_auc": auc,
        "metricas": metricas,
    }


def correr_experimento(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    modelos: list[str],
    max_features: int = 50_000,
) -> list[dict]:
    """Entrena y evalúa una lista de modelos sobre el mismo par train/test."""
    resultados = []
    for nombre in modelos:
        print(f"  entrenando {nombre} ...", flush=True)
        resultados.append(
            entrenar_evaluar(nombre, df_train, df_test, max_features=max_features)
        )
    return resultados
