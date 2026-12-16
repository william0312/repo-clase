"""Despliegue del clasificador de sentimiento (prototipo local)."""

from rockalparque.despliegue.modelo import (
    Clasificador,
    cargar,
    construir_pipeline,
    entrenar,
    guardar,
)

__all__ = [
    "Clasificador",
    "cargar",
    "construir_pipeline",
    "entrenar",
    "guardar",
]
