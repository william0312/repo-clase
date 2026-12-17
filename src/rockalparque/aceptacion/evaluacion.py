"""Arma la corrida de aceptación a partir de un corpus y de predicciones.

Las métricas salen de los comentarios con etiqueta humana. El perfil de
drift sale del corpus analítico completo, porque es la población que puede
cambiar entre ediciones o entre una corrida y la siguiente.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rockalparque.aceptacion.drift import (
    VERSION,
    conteo_clases,
    perfil_rasgos,
)
from rockalparque.modelado.metricas import ETIQUETAS, metricas_clasificacion

NOTA_LOGREG = (
    "Entrenada solo con TASS 2020. Estos comentarios no entraron al ajuste, "
    "así que la medición es de transferencia al festival."
)
ADVERTENCIA_ROBERTUITO = (
    "Parte de estos 586 comentarios entró al ajuste de dominio. Esta cifra "
    "vigila el artefacto guardado; no reemplaza el F1 macro de 0,7588 medido "
    "en los 116 comentarios apartados del notebook."
)


def predecir_en_lotes(clasificador, textos: list[str], tamano_lote: int = 32):
    """Clasifica por lotes y devuelve etiquetas y probabilidades alineadas."""
    predicciones = []
    probabilidades = []
    total = len(textos)
    for inicio in range(0, total, tamano_lote):
        lote = textos[inicio : inicio + tamano_lote]
        for fila in clasificador.clasificar_lote(lote):
            predicciones.append(fila["polaridad"])
            probabilidades.append(fila["probabilidades"])
        print(f"    {min(inicio + tamano_lote, total)}/{total}", flush=True)
    return predicciones, probabilidades


def _probabilidad_media(filas: list[dict]) -> dict[str, float]:
    if not filas:
        return {etiqueta: 0.0 for etiqueta in ETIQUETAS}
    return {
        etiqueta: float(np.mean([fila[etiqueta] for fila in filas]))
        for etiqueta in ETIQUETAS
    }


def _perfil_predicciones(predicciones, probabilidades, ediciones: pd.Series) -> dict:
    def bloque(indices):
        preds = [predicciones[i] for i in indices]
        probas = [probabilidades[i] for i in indices]
        return {
            "n": int(len(indices)),
            "conteo": conteo_clases(preds),
            "probabilidad_media": _probabilidad_media(probas),
        }

    indices = list(range(len(predicciones)))
    por_edicion = {}
    for edicion, grupo in ediciones.groupby(ediciones).groups.items():
        por_edicion[str(edicion)] = bloque(list(grupo))
    return {"global": bloque(indices), "por_edicion": por_edicion}


def _metricas_por_edicion(y_true, y_pred, ediciones: pd.Series) -> dict:
    salida = {}
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    grupos = ediciones.to_numpy()
    for edicion in sorted(set(grupos), key=str):
        mascara = grupos == edicion
        salida[str(edicion)] = metricas_clasificacion(y_true[mascara], y_pred[mascara])
    return salida


def acuerdo_modelos(corrida: dict) -> dict | None:
    """Proporción de comentarios en los que dos modelos predicen la misma clase."""
    nombres = list(corrida["modelos"])
    if len(nombres) != 2:
        return None
    primero, segundo = nombres
    a = np.asarray(corrida["modelos"][primero]["predicciones_crudas"])
    b = np.asarray(corrida["modelos"][segundo]["predicciones_crudas"])
    igual = a == b
    return {
        "modelos": [primero, segundo],
        "n": int(len(igual)),
        "acuerdo": float(igual.mean()) if len(igual) else 0.0,
        "desacuerdo": float(1.0 - igual.mean()) if len(igual) else 0.0,
    }


def construir_corrida(df: pd.DataFrame, modelos: dict[str, dict]) -> dict:
    """Construye el perfil que se guarda como referencia y como evaluación.

    ``modelos`` mapea el nombre del modelo a un dict con ``pred`` (lista de
    clases alineada con ``df``), ``proba``, ``nota`` y, si aplica,
    ``advertencia``.
    """
    trabajo = df.reset_index(drop=True).copy()
    trabajo["Año_Edición"] = trabajo["Año_Edición"].astype(int).astype(str)
    etiquetados = trabajo["fuente_etiqueta"].eq("humana") & trabajo["categoria"].isin(ETIQUETAS)
    muestra = trabajo.loc[etiquetados]
    ediciones = trabajo["Año_Edición"]

    modelos_salida = {}
    for nombre, info in modelos.items():
        pred = list(info["pred"])
        proba = list(info["proba"])
        if len(pred) != len(trabajo):
            raise ValueError(
                f"{nombre} devolvió {len(pred)} predicciones para {len(trabajo)} comentarios."
            )
        y_true = muestra["categoria"].tolist()
        y_pred = [pred[i] for i in muestra.index]
        modelos_salida[nombre] = {
            "nota": info.get("nota", ""),
            "advertencia": info.get("advertencia"),
            "metricas": metricas_clasificacion(y_true, y_pred),
            "por_edicion": _metricas_por_edicion(
                y_true, y_pred, muestra["Año_Edición"]
            ),
            "predicciones": _perfil_predicciones(pred, proba, ediciones),
            "predicciones_crudas": pred,
        }

    corrida = {
        "version": VERSION,
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus": {
            "n": int(len(trabajo)),
            "descripcion": (
                "Corpus analítico de Rock al Parque. Las métricas usan solo "
                "los comentarios con etiqueta humana; el drift de rasgos y de "
                "predicciones usa el corpus completo."
            ),
            "por_edicion": {
                str(edicion): int(n)
                for edicion, n in ediciones.value_counts().sort_index().items()
            },
            "rasgos": {
                "global": perfil_rasgos(trabajo),
                "por_edicion": {
                    str(edicion): perfil_rasgos(grupo)
                    for edicion, grupo in trabajo.groupby("Año_Edición", sort=True)
                },
            },
            "etiquetas_humanas": {
                "n": int(len(muestra)),
                "descripcion": (
                    "Muestra etiquetada a mano, ya incorporada al corpus "
                    "analítico. Proviene de Con_etiqueta.xlsx."
                ),
                "global": conteo_clases(muestra["categoria"].tolist()),
                "por_edicion": {
                    str(edicion): conteo_clases(grupo["categoria"].tolist())
                    for edicion, grupo in muestra.groupby("Año_Edición", sort=True)
                },
            },
        },
        "modelos": modelos_salida,
    }
    corrida["acuerdo"] = acuerdo_modelos(corrida)
    return corrida


def corrida_publica(corrida: dict) -> dict:
    """Quita las listas de predicciones, que no hacen falta en el JSON."""
    salida = {
        "version": corrida["version"],
        "fecha": corrida["fecha"],
        "corpus": corrida["corpus"],
        "acuerdo": corrida["acuerdo"],
        "modelos": {},
    }
    for nombre, modelo in corrida["modelos"].items():
        salida["modelos"][nombre] = {
            clave: valor
            for clave, valor in modelo.items()
            if clave != "predicciones_crudas"
        }
    return salida
