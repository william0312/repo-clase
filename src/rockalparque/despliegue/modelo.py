"""Artefacto desplegable: TF-IDF + regresión logística.

El modelo analítico de la fase 3 es RoBERTuito, pero sus pesos no están
versionados y exigen GPU. Este módulo empaqueta la línea base reproducible
(la misma regresión logística del reporte de modelos) para servirla en CPU.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from rockalparque.modelado.caracteristicas import limpiar_texto_svm

RUTA_POR_DEFECTO = Path("models/sentimiento_logreg.joblib")
RUTA_ROBERTUITO = Path("models/robertuito_entrenado")
NOMBRE_MODELO = "tfidf-logreg-tass"
MAX_FEATURES = 50_000


def limpiar_lote(textos):
    """Aplica la limpieza TF-IDF a una secuencia de comentarios."""
    return [limpiar_texto_svm(t if isinstance(t, str) else "") for t in textos]


def construir_pipeline(max_features: int = MAX_FEATURES, min_df: int = 2) -> Pipeline:
    """Arma el pipeline sin entrenar, con la misma configuración de la fase 3."""
    vectorizador = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        sublinear_tf=True,
        lowercase=False,
    )
    clasificador = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
        solver="lbfgs",
    )
    return Pipeline(
        [
            ("limpieza", FunctionTransformer(limpiar_lote, validate=False)),
            ("tfidf", vectorizador),
            ("clf", clasificador),
        ]
    )


def entrenar(
    df: pd.DataFrame, max_features: int = MAX_FEATURES, min_df: int = 2
) -> "Clasificador":
    """Ajusta el pipeline con las columnas ``texto`` y ``polaridad``."""
    pipeline = construir_pipeline(max_features=max_features, min_df=min_df)
    textos = df["texto"].tolist()
    etiquetas = df["polaridad"].tolist()
    pipeline.fit(textos, etiquetas)
    vocabulario = int(len(pipeline.named_steps["tfidf"].vocabulary_))
    metadata = {
        "nombre": NOMBRE_MODELO,
        "descripcion": (
            "TF-IDF (unigramas y bigramas) y regresión logística balanceada, "
            "entrenada con TASS 2020. Es el modelo operativo del prototipo; "
            "RoBERTuito sigue siendo el modelo analítico de la fase 3."
        ),
        "n_train": int(len(df)),
        "vocabulario": vocabulario,
        "max_features": int(max_features),
        "clases": [str(c) for c in pipeline.named_steps["clf"].classes_],
        "entrenado_en": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return Clasificador(pipeline, metadata)


class Clasificador:
    """Pipeline entrenado y los metadatos que lo acompañan."""

    def __init__(self, pipeline: Pipeline, metadata: dict):
        self.pipeline = pipeline
        self.metadata = metadata

    def clasificar(self, texto: str) -> dict:
        """Devuelve la polaridad y la probabilidad de cada clase."""
        prediccion = self.pipeline.predict([texto])[0]
        probabilidades = self.pipeline.predict_proba([texto])[0]
        clases = self.pipeline.named_steps["clf"].classes_
        return {
            "polaridad": str(prediccion),
            "probabilidades": {
                str(clase): round(float(prob), 4)
                for clase, prob in zip(clases, probabilidades)
            },
            "modelo": self.metadata.get("nombre", NOMBRE_MODELO),
        }

    def clasificar_lote(self, textos: list[str]) -> list[dict]:
        """Clasifica varios comentarios en una sola llamada al modelo."""
        if not textos:
            return []
        predicciones = self.pipeline.predict(textos)
        probabilidades = self.pipeline.predict_proba(textos)
        clases = self.pipeline.named_steps["clf"].classes_
        nombre = self.metadata.get("nombre", NOMBRE_MODELO)
        salida = []
        for texto, pred, proba in zip(textos, predicciones, probabilidades):
            salida.append(
                {
                    "texto": texto,
                    "polaridad": str(pred),
                    "probabilidades": {
                        str(clase): round(float(p), 4)
                        for clase, p in zip(clases, proba)
                    },
                    "modelo": nombre,
                }
            )
        return salida


def guardar(clasificador: Clasificador, ruta: Path = RUTA_POR_DEFECTO) -> Path:
    """Escribe el pipeline (joblib) y un JSON legible con los metadatos."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clasificador.pipeline, ruta)
    ruta.with_suffix(".json").write_text(
        json.dumps(clasificador.metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ruta


def resolver_modelo(
    ruta: Path | None = None,
    robertuito: Path = RUTA_ROBERTUITO,
    logreg: Path = RUTA_POR_DEFECTO,
) -> Path:
    """Elige RoBERTuito si la carpeta está en disco; si no, la regresión logística.

    Una ruta explícita (``--modelo`` o ``MODELO_PATH``) se respeta tal cual.
    """
    if ruta is not None:
        return Path(ruta)
    if (robertuito / "config.json").is_file():
        return robertuito
    return logreg


def cargar(ruta: Path = RUTA_POR_DEFECTO):
    """Carga un ``.joblib`` o una carpeta de RoBERTuito.

    La ruta puede venir de la variable MODELO_PATH.
    """
    ruta = Path(ruta)
    if ruta.is_dir():
        from rockalparque.despliegue.robertuito import cargar_robertuito

        return cargar_robertuito(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No está el modelo en {ruta}. "
            "Genera el artefacto con scripts/deployment/exportar.py "
            "o pasa la carpeta exportada de RoBERTuito."
        )
    pipeline = joblib.load(ruta)
    meta_path = ruta.with_suffix(".json")
    metadata = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return Clasificador(pipeline, metadata)
