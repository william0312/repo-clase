"""Drift de datos y de predicciones para vigilar modelos futuros.

El PSI (índice de estabilidad de la población) resume si dos distribuciones
se parecen. Vale 0 cuando son iguales. Los umbrales que usa el proyecto son
los habituales en monitoreo de modelos:

- menos de 0,10: estable
- de 0,10 a menos de 0,25: cambio moderado
- 0,25 o más: cambio alto, conviene revisar

Los bordes de los histogramas forman parte del contrato de ``referencia.json``.
Cambiarlos invalida la comparación con una referencia ya guardada: hay que
subir ``VERSION``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from rockalparque.modelado.metricas import ETIQUETAS

VERSION = 1
EDICION_BASE = "2023"
PSI_ESTABLE = 0.10
PSI_ALTO = 0.25
CAIDA_F1_MODERADA = 0.02
CAIDA_F1_ALTA = 0.05

# El último borde es un techo abierto. La etiqueta de ese bin es ``>=izquierda``.
RASGOS = {
    "n_caracteres": [0, 20, 50, 100, 200, 400, 10**9],
    "n_palabras": [0, 3, 8, 15, 30, 10**9],
    "n_emojis": [0, 1, 2, 10**9],
    "ratio_mayusculas": [0.0, 0.05, 0.2, 0.5, 10**9],
    "n_exclamaciones": [0, 1, 10**9],
    "n_interrogaciones": [0, 1, 10**9],
}


def _fmt(borde: float) -> str:
    if float(borde).is_integer():
        return str(int(borde))
    return str(borde)


def claves_de_bins(bordes: Sequence[float]) -> list[str]:
    """Nombres estables de cada intervalo, de izquierda a derecha."""
    claves = []
    for i in range(len(bordes) - 1):
        izquierda = _fmt(bordes[i])
        if i == len(bordes) - 2:
            claves.append(f">={izquierda}")
        else:
            claves.append(f"[{izquierda},{_fmt(bordes[i + 1])})")
    return claves


def histograma(valores, bordes: Sequence[float]) -> dict[str, int]:
    """Cuenta valores en bins cerrados por la izquierda.

    Un valor igual al corte entra en el bin de la derecha: 20 cae en
    ``[20,50)`` y no en ``[0,20)``.
    """
    valores = np.asarray(valores, dtype=float)
    claves = claves_de_bins(bordes)
    conteo = {clave: 0 for clave in claves}
    if len(valores) == 0:
        return conteo
    indices = np.digitize(valores, list(bordes)[1:-1], right=False)
    for indice, clave in enumerate(claves):
        conteo[clave] = int((indices == indice).sum())
    return conteo


def perfil_rasgos(df, rasgos: Mapping[str, Sequence[float]] = RASGOS) -> dict:
    """Histogramas de los rasgos de superficie que pueden moverse con el tiempo."""
    perfil = {}
    for nombre, bordes in rasgos.items():
        if nombre not in df.columns:
            raise KeyError(f"El corpus no trae la columna {nombre}.")
        perfil[nombre] = histograma(df[nombre].fillna(0).to_numpy(), bordes)
    return perfil


def conteo_clases(etiquetas, clases: Sequence[str] = ETIQUETAS) -> dict[str, int]:
    """Cuenta N, NEU y P. Ignora cualquier otro valor."""
    conteo = {clase: 0 for clase in clases}
    for etiqueta in etiquetas:
        if etiqueta in conteo:
            conteo[etiqueta] += 1
    return conteo


def _proporcion(conteos: Mapping, claves: Sequence[str]) -> np.ndarray:
    vector = np.array([float(conteos.get(clave, 0)) for clave in claves], dtype=float)
    total = vector.sum()
    if total <= 0:
        vector = np.ones(len(claves), dtype=float)
    else:
        vector = vector / total
    vector = np.clip(vector, 1e-6, None)
    return vector / vector.sum()


def psi(referencia: Mapping, actual: Mapping, claves: Sequence[str]) -> float:
    """PSI entre dos conteos. El orden de los argumentos no cambia el valor."""
    esperado = _proporcion(referencia, claves)
    observado = _proporcion(actual, claves)
    return float(np.sum((observado - esperado) * np.log(observado / esperado)))


def veredicto_psi(valor: float) -> str:
    """Traduce un PSI a estable, moderado o alto."""
    if valor < PSI_ESTABLE:
        return "estable"
    if valor < PSI_ALTO:
        return "moderado"
    return "alto"


def veredicto_f1(delta: float) -> str:
    """Traduce la diferencia de F1 macro (actual menos referencia).

    Una subida de más de 0,02 se marca como mejora. Una caída de más de
    0,05 se marca como alta.
    """
    if delta < -CAIDA_F1_ALTA:
        return "caida_alta"
    if delta < -CAIDA_F1_MODERADA:
        return "caida_moderada"
    if delta > CAIDA_F1_MODERADA:
        return "mejora"
    return "estable"


def comparar_rasgos(referencia: Mapping, actual: Mapping) -> dict:
    """PSI de cada rasgo. Las claves de bins salen de la referencia."""
    detalle = {}
    for rasgo, bins_ref in referencia.items():
        claves = list(bins_ref)
        valor = psi(bins_ref, actual.get(rasgo, {}), claves)
        detalle[rasgo] = {
            "psi": valor,
            "veredicto": veredicto_psi(valor),
        }
    if not detalle:
        return {"por_rasgo": {}, "psi_maximo": 0.0, "veredicto": "estable"}
    rasgo_maximo, bloque = max(detalle.items(), key=lambda item: item[1]["psi"])
    return {
        "por_rasgo": detalle,
        "rasgo_maximo": rasgo_maximo,
        "psi_maximo": bloque["psi"],
        "veredicto": bloque["veredicto"],
    }


def _bloque_psi(referencia: Mapping, actual: Mapping, claves: Sequence[str]) -> dict:
    valor = psi(referencia, actual, claves)
    return {"psi": valor, "veredicto": veredicto_psi(valor)}


def drift_entre_ediciones(corrida: Mapping, edicion_base: str = EDICION_BASE) -> dict:
    """Compara cada edición contra la edición base, dentro de una misma corrida.

    Los rasgos y las predicciones usan todos los comentarios de la edición.
    El F1 y las etiquetas humanas usan solo la muestra etiquetada.
    """
    rasgos = corrida["corpus"]["rasgos"]["por_edicion"]
    etiquetas = corrida["corpus"]["etiquetas_humanas"]["por_edicion"]
    if edicion_base not in rasgos:
        raise KeyError(f"No está la edición base {edicion_base} en el corpus.")

    ediciones = {}
    for edicion in rasgos:
        if edicion == edicion_base:
            continue
        bloque = {
            "rasgos": comparar_rasgos(rasgos[edicion_base], rasgos[edicion]),
            "etiquetas_humanas": _bloque_psi(
                etiquetas[edicion_base], etiquetas[edicion], ETIQUETAS
            ),
            "modelos": {},
        }
        for nombre, modelo in corrida["modelos"].items():
            pred = modelo["predicciones"]["por_edicion"]
            psi_pred = psi(pred[edicion_base]["conteo"], pred[edicion]["conteo"], ETIQUETAS)
            f1_base = modelo["por_edicion"][edicion_base]["f1_macro"]
            f1_edicion = modelo["por_edicion"][edicion]["f1_macro"]
            delta = f1_edicion - f1_base
            bloque["modelos"][nombre] = {
                "psi_predicciones": psi_pred,
                "veredicto_predicciones": veredicto_psi(psi_pred),
                "f1_macro": f1_edicion,
                "delta_f1_macro": delta,
                "veredicto_f1": veredicto_f1(delta),
            }
        ediciones[edicion] = bloque
    return {"edicion_base": edicion_base, "ediciones": ediciones}


def _campeon(modelos: Mapping) -> tuple[str, Mapping]:
    return max(modelos.items(), key=lambda item: item[1]["metricas"]["f1_macro"])


def comparar_corridas(referencia: Mapping, actual: Mapping) -> dict:
    """Compara una corrida nueva contra la referencia guardada.

    Si el modelo conserva el nombre, se compara consigo mismo. Si el nombre
    es nuevo, se compara contra el de mayor F1 macro de la referencia.
    """
    if referencia.get("version") != actual.get("version"):
        raise ValueError(
            "La referencia y la corrida actual no comparten version. "
            f"Referencia={referencia.get('version')}, actual={actual.get('version')}."
        )

    datos = {
        "n_referencia": referencia["corpus"]["n"],
        "n_actual": actual["corpus"]["n"],
        "rasgos": comparar_rasgos(
            referencia["corpus"]["rasgos"]["global"],
            actual["corpus"]["rasgos"]["global"],
        ),
        "etiquetas_humanas": _bloque_psi(
            referencia["corpus"]["etiquetas_humanas"]["global"],
            actual["corpus"]["etiquetas_humanas"]["global"],
            ETIQUETAS,
        ),
    }
    modelos = {}
    for nombre, modelo in actual["modelos"].items():
        if nombre in referencia["modelos"]:
            contra = nombre
            base = referencia["modelos"][nombre]
            mismo_nombre = True
        else:
            contra, base = _campeon(referencia["modelos"])
            mismo_nombre = False
        delta_f1 = modelo["metricas"]["f1_macro"] - base["metricas"]["f1_macro"]
        delta_acc = modelo["metricas"]["accuracy"] - base["metricas"]["accuracy"]
        modelos[nombre] = {
            "contra": contra,
            "mismo_nombre": mismo_nombre,
            "delta_f1_macro": delta_f1,
            "delta_accuracy": delta_acc,
            "veredicto_f1": veredicto_f1(delta_f1),
            "predicciones": _bloque_psi(
                base["predicciones"]["global"]["conteo"],
                modelo["predicciones"]["global"]["conteo"],
                ETIQUETAS,
            ),
        }
    return {"datos": datos, "modelos": modelos}
