"""Informe en Markdown de la evaluación y del drift."""

from __future__ import annotations

from rockalparque.modelado.metricas import ETIQUETAS

_VEREDICTO = {
    "estable": "estable",
    "moderado": "moderado",
    "alto": "alto",
    "caida_moderada": "caída moderada",
    "caida_alta": "caída alta",
    "mejora": "mejora",
}


def _n(valor: float, decimales: int = 4) -> str:
    return f"{valor:.{decimales}f}"


def _veredicto(clave: str) -> str:
    return _VEREDICTO.get(clave, clave)


def _tabla_metricas(modelos: dict) -> str:
    filas = [
        "| Modelo | n | Exactitud | F1 macro | F1 N | F1 NEU | F1 P |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nombre, modelo in modelos.items():
        metricas = modelo["metricas"]
        por_clase = metricas["f1_por_clase"]
        filas.append(
            f"| {nombre} | {metricas['n']} | {_n(metricas['accuracy'])} | "
            f"{_n(metricas['f1_macro'])} | {_n(por_clase['N'])} | "
            f"{_n(por_clase['NEU'])} | {_n(por_clase['P'])} |"
        )
    return "\n".join(filas)


def _tabla_confusion(matriz: list[list[int]]) -> str:
    encabezado = "| Real \\ predicho | " + " | ".join(ETIQUETAS) + " |"
    separador = "|---|" + "|".join(["---:"] * len(ETIQUETAS)) + "|"
    filas = [encabezado, separador]
    for etiqueta, fila in zip(ETIQUETAS, matriz):
        celdas = " | ".join(str(valor) for valor in fila)
        filas.append(f"| {etiqueta} | {celdas} |")
    return "\n".join(filas)


def _tabla_por_edicion(modelos: dict) -> str:
    filas = [
        "| Modelo | Edición | n | Exactitud | F1 macro |",
        "|---|---:|---:|---:|---:|",
    ]
    for nombre, modelo in modelos.items():
        for edicion, metricas in modelo["por_edicion"].items():
            filas.append(
                f"| {nombre} | {edicion} | {metricas['n']} | "
                f"{_n(metricas['accuracy'])} | {_n(metricas['f1_macro'])} |"
            )
    return "\n".join(filas)


def _tabla_psi_rasgos(drift: dict) -> str:
    ediciones = list(drift["ediciones"])
    rasgos = []
    for edicion in ediciones:
        rasgos = list(drift["ediciones"][edicion]["rasgos"]["por_rasgo"])
        break
    filas = [
        "| Rasgo | "
        + " | ".join(f"PSI {edicion} vs {drift['edicion_base']}" for edicion in ediciones)
        + " |",
        "|---|" + "|".join(["---:"] * len(ediciones)) + "|",
    ]
    for rasgo in rasgos:
        celdas = []
        for edicion in ediciones:
            bloque = drift["ediciones"][edicion]["rasgos"]["por_rasgo"][rasgo]
            celdas.append(f"{_n(bloque['psi'])} ({_veredicto(bloque['veredicto'])})")
        filas.append(f"| {rasgo} | " + " | ".join(celdas) + " |")
    return "\n".join(filas)


def _resumen_muestra(humanas: dict) -> str:
    """n por edición, no el diccionario de clases."""
    partes = [
        f"{anio}={sum(conteo.values())}"
        for anio, conteo in humanas["por_edicion"].items()
    ]
    global_ = ", ".join(f"{clase}={n}" for clase, n in humanas["global"].items())
    return (
        f"Muestra etiquetada: {humanas['n']} comentarios de `Con_etiqueta.xlsx` "
        f"({', '.join(partes)}). {global_}."
    )


def _tabla_etiquetas(humanas: dict) -> str:
    filas = [
        "| Edición | n | N | NEU | P |",
        "|---|---:|---:|---:|---:|",
    ]
    for anio, conteo in humanas["por_edicion"].items():
        filas.append(
            f"| {anio} | {sum(conteo.values())} | {conteo['N']} | "
            f"{conteo['NEU']} | {conteo['P']} |"
        )
    return "\n".join(filas)


def _seccion_drift(drift: dict, modelos: dict) -> str:
    base = drift["edicion_base"]
    lineas = [
        "## Drift entre ediciones",
        "",
        f"La edición {base} es la referencia. Cada cifra de abajo dice qué tanto "
        "se aleja una edición posterior de esa referencia.",
        "",
        "El PSI compara dos distribuciones. Cero significa que son iguales. "
        "Por debajo de 0.10 el cambio se trata como estable, entre 0.10 y 0.25 "
        "como moderado, y desde 0.25 como alto.",
        "",
        "En el F1 macro, una caída de más de 0.02 respecto a "
        f"{base} se marca como moderada y una de más de 0.05 como alta.",
        "",
        "### Rasgos del texto",
        "",
        "Estos PSI usan todos los comentarios de la edición (largo, palabras, "
        "emojis, mayúsculas, exclamaciones e interrogaciones).",
        "",
        _tabla_psi_rasgos(drift),
        "",
        "### Etiquetas humanas y predicciones",
        "",
        "El PSI de etiquetas usa solo la muestra etiquetada. El PSI de "
        "predicciones usa todos los comentarios de la edición. El F1 de la "
        "fila también es solo de la muestra etiquetada.",
        "",
        "| Edición | PSI etiquetas | "
        + " | ".join(f"PSI pred. {nombre}" for nombre in modelos)
        + " | "
        + " | ".join(f"Δ F1 {nombre}" for nombre in modelos)
        + " |",
        "|---|" + "|".join(["---:"] * (1 + 2 * len(modelos))) + "|",
    ]
    for edicion, bloque in drift["ediciones"].items():
        etiquetas = bloque["etiquetas_humanas"]
        celdas = [
            edicion,
            f"{_n(etiquetas['psi'])} ({_veredicto(etiquetas['veredicto'])})",
        ]
        for nombre in modelos:
            pred = bloque["modelos"][nombre]
            celdas.append(
                f"{_n(pred['psi_predicciones'])} ({_veredicto(pred['veredicto_predicciones'])})"
            )
        for nombre in modelos:
            pred = bloque["modelos"][nombre]
            celdas.append(
                f"{pred['delta_f1_macro']:+.4f} ({_veredicto(pred['veredicto_f1'])})"
            )
        lineas.append("| " + " | ".join(celdas) + " |")
    lineas.extend(
        [
            "",
            "El PSI de las etiquetas humanas mide la mezcla de la muestra "
            "anotada, no la de todo YouTube. Si ese PSI sube y el de los rasgos "
            "sigue bajo, cambió la composición de lo etiquetado y no la forma "
            "de los comentarios.",
        ]
    )
    return "\n".join(lineas)


def _seccion_comparacion(comparacion: dict) -> str:
    datos = comparacion["datos"]
    lineas = [
        "## Comparación con la referencia",
        "",
        "Esta sección aparece cuando la corrida recibe un `referencia.json` "
        "de un modelo o de un corpus anterior.",
        "",
        f"Comentarios en la referencia: {datos['n_referencia']}. "
        f"Comentarios en esta corrida: {datos['n_actual']}.",
        "",
        f"PSI máximo de los rasgos del texto: {_n(datos['rasgos']['psi_maximo'])} "
        f"({_veredicto(datos['rasgos']['veredicto'])}, rasgo "
        f"{datos['rasgos']['rasgo_maximo']}).",
        "",
        f"PSI de las etiquetas humanas: {_n(datos['etiquetas_humanas']['psi'])} "
        f"({_veredicto(datos['etiquetas_humanas']['veredicto'])}).",
        "",
        "| Modelo actual | Contra | Δ exactitud | Δ F1 macro | PSI predicciones |",
        "|---|---|---:|---:|---:|",
    ]
    for nombre, bloque in comparacion["modelos"].items():
        contra = bloque["contra"]
        if not bloque["mismo_nombre"]:
            contra = f"{contra} (mayor F1 de la referencia)"
        lineas.append(
            f"| {nombre} | {contra} | {bloque['delta_accuracy']:+.4f} | "
            f"{bloque['delta_f1_macro']:+.4f} ({_veredicto(bloque['veredicto_f1'])}) | "
            f"{_n(bloque['predicciones']['psi'])} "
            f"({_veredicto(bloque['predicciones']['veredicto'])}) |"
        )
    lineas.extend(
        [
            "",
            "Si el corpus es el mismo, un PSI alto de predicciones indica que "
            "el modelo nuevo no clasifica igual. Si el corpus cambió, el PSI "
            "de rasgos dice si el cambio está en los textos y no solo en el modelo.",
        ]
    )
    return "\n".join(lineas)


def informe_markdown(evaluacion: dict) -> str:
    """Devuelve el informe de la corrida."""
    corpus = evaluacion["corpus"]
    modelos = evaluacion["modelos"]
    humanas = corpus["etiquetas_humanas"]
    lineas = [
        "# Evaluación de aceptación",
        "",
        corpus["descripcion"],
        "",
        f"Corpus completo: {corpus['n']} comentarios "
        f"({', '.join(f'{anio}={n}' for anio, n in corpus['por_edicion'].items())}).",
        "",
        _resumen_muestra(humanas),
        "",
        _tabla_etiquetas(humanas),
        "",
        "## Métricas",
        "",
        "Conjunto de evaluación: los comentarios con etiqueta humana. "
        "No se reentrena ningún modelo; se cargan los artefactos guardados.",
        "",
        _tabla_metricas(modelos),
        "",
    ]
    for nombre, modelo in modelos.items():
        if modelo.get("nota"):
            lineas.append(f"**{nombre}.** {modelo['nota']}")
            lineas.append("")
        if modelo.get("advertencia"):
            lineas.append(f"**Aviso sobre {nombre}.** {modelo['advertencia']}")
            lineas.append("")
        lineas.append(f"Matriz de confusión de {nombre} (filas: real, columnas: predicho).")
        lineas.append("")
        lineas.append(_tabla_confusion(modelo["metricas"]["matriz_confusion"]))
        lineas.append("")

    lineas.extend(
        [
            "## Métricas por edición",
            "",
            "El mismo conjunto etiquetado, partido por `Año_Edición`. "
            "Sirve para ver si la calidad del modelo se sostiene de un año a otro.",
            "",
            _tabla_por_edicion(modelos),
            "",
            _seccion_drift(evaluacion["drift_temporal"], modelos),
            "",
        ]
    )

    acuerdo = evaluacion.get("acuerdo")
    if acuerdo:
        primero, segundo = acuerdo["modelos"]
        lineas.extend(
            [
                "## Acuerdo entre modelos",
                "",
                f"{primero} y {segundo} predicen la misma clase en el "
                f"{acuerdo['acuerdo'] * 100:.1f} % de los {acuerdo['n']} comentarios "
                f"del corpus. El desacuerdo es {acuerdo['desacuerdo'] * 100:.1f} %.",
                "",
            ]
        )

    if evaluacion.get("comparacion"):
        lineas.append(_seccion_comparacion(evaluacion["comparacion"]))
        lineas.append("")

    lineas.extend(
        [
            "## Cómo volver a evaluar",
            "",
            "Sin argumentos, el script mide los modelos que ya están en el "
            "repositorio: `models/sentimiento_logreg.joblib` y "
            "`models/robertuito_entrenado`.",
            "",
            "```bash",
            "python scripts/acceptance/evaluar.py",
            "```",
            "",
            "Esa corrida deja `reports/acceptance/referencia.json`. "
            "Un modelo distinto se compara contra esa foto. La carpeta del "
            "modelo nuevo tiene que existir.",
            "",
            "```bash",
            "python scripts/acceptance/evaluar.py \\",
            "  --referencia reports/acceptance/referencia.json \\",
            "  --robertuito models/robertuito_nuevo",
            "```",
            "",
            "Sin `--actualizar-referencia`, la foto original no se pisa.",
            "",
        ]
    )
    return "\n".join(lineas)
