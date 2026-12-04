"""Estadísticos y figuras del corpus analítico y de TASS 2020."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, kruskal
from sklearn.feature_selection import mutual_info_classif

from rockalparque.texto import texto_para_tfidf

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"axes.titlesize": 13, "figure.dpi": 120, "savefig.dpi": 140})

COLOR_POLARIDAD = {"P": "#2a9d8f", "NEU": "#e9c46a", "N": "#e76f51"}
COLOR_EDICION = {2023: "#264653", 2024: "#2a9d8f", 2025: "#e9c46a"}
ORDEN_POLARIDAD = ["P", "NEU", "N"]
PAISES = {"es": "España", "mx": "México", "pe": "Perú", "uy": "Uruguay", "cr": "Costa Rica"}
ETIQUETA_POLARIDAD = {"P": "Positivo", "NEU": "Neutro", "N": "Negativo"}

_STOP = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "más", "mas",
    "pero", "sus", "le", "ya", "o", "este", "sí", "si", "porque", "esta",
    "entre", "cuando", "muy", "sin", "sobre", "también", "tambien", "me", "hasta",
    "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos", "uno",
    "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto",
    "mí", "mi", "antes", "algunos", "qué", "que", "unos", "yo", "otro", "otras",
    "otra", "él", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos",
    "cual", "poco", "ella", "estar", "estas", "algunas", "algo", "nosotros",
    "tu", "te", "ti", "es", "son", "ser", "fue", "era", "han", "tiene", "tengo",
    "está", "estan", "están", "estoy", "the", "and", "to", "of", "in", "it",
    "rock", "parque", "al",
}


def grupo_idioma(codigo: str) -> str:
    if codigo == "es":
        return "Español"
    if codigo == "en":
        return "Inglés"
    if codigo == "indeterminado":
        return "Indeterminado"
    return "Otro"


def _guardar(fig: plt.Figure, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def _cramer(tabla: pd.DataFrame) -> dict:
    chi2, p, dof, _ = chi2_contingency(tabla)
    n = float(tabla.to_numpy().sum())
    r, k = tabla.shape
    v = (chi2 / (n * (min(r, k) - 1))) ** 0.5 if n and min(r, k) > 1 else 0.0
    return {"chi2": chi2, "p": p, "dof": int(dof), "cramer_v": v, "n": int(n)}


def _tokens(serie: pd.Series, n: int = 12) -> pd.Series:
    piezas: list[str] = []
    for texto in serie.fillna(""):
        for token in texto_para_tfidf(str(texto)).split():
            if len(token) >= 4 and token not in _STOP and not token.isdigit():
                piezas.append(token)
    if not piezas:
        return pd.Series(dtype=int)
    return pd.Series(piezas).value_counts().head(n)


def _tramos_likes(likes: pd.Series) -> pd.Series:
    return pd.cut(
        likes,
        bins=[-0.1, 0, 1, 4, 10, np.inf],
        labels=["0", "1", "2-4", "5-10", "11 o más"],
    )


def construir_resumen(corpus: pd.DataFrame, tass: pd.DataFrame, fuera: pd.DataFrame) -> dict:
    """Tablas que alimentan el reporte. No incluye texto de comentarios."""
    etiq = corpus[corpus["fuente_etiqueta"].eq("humana")].copy()
    tabla = pd.crosstab(etiq["Año_Edición"], etiq["categoria"])
    tabla = tabla.reindex(columns=ORDEN_POLARIDAD)
    asociacion = _cramer(tabla)

    rasgos = [
        "n_caracteres", "n_palabras", "Likes", "n_emojis", "n_exclamaciones",
        "n_interrogaciones", "n_menciones", "n_hashtags", "ratio_mayusculas", "Año_Edición",
    ]
    discretos = [False, False, False, False, False, False, False, False, False, True]
    x = etiq[rasgos].astype(float)
    y = etiq["categoria"]
    mi = mutual_info_classif(x, y, discrete_features=discretos, random_state=0)
    ranking = (
        pd.Series(mi, index=rasgos)
        .sort_values(ascending=False)
        .rename("informacion_mutua")
    )

    def _kw(columna: str) -> dict:
        grupos = [g[columna].to_numpy() for _, g in etiq.groupby("categoria") if len(g)]
        stat, p = kruskal(*grupos)
        return {"H": float(stat), "p": float(p)}

    por_video = corpus.groupby("Video_ID").size()
    top10 = int(max(1, round(len(por_video) * 0.1)))
    Idioma = corpus["idioma"].value_counts()
    archivo = corpus["Idioma_Detectado"].fillna("sin dato (muestra etiquetada)")

    return {
        "n_analitico": int(len(corpus)),
        "n_humana": int(len(etiq)),
        "n_sin_etiqueta": int(corpus["fuente_etiqueta"].eq("sin_etiqueta").sum()),
        "n_videos": int(corpus["Video_ID"].nunique()),
        "n_autores": int(corpus["Autor"].nunique()),
        "por_edicion": {str(k): int(v) for k, v in corpus["Año_Edición"].value_counts().sort_index().items()},
        "videos_por_edicion": {
            str(k): int(v) for k, v in corpus.groupby("Año_Edición")["Video_ID"].nunique().items()
        },
        "fecha_min": str(corpus["Fecha_Comentario"].min()),
        "fecha_max": str(corpus["Fecha_Comentario"].max()),
        "longitud": corpus["n_caracteres"].describe().round(1).to_dict(),
        "palabras": corpus["n_palabras"].describe().round(1).to_dict(),
        "likes": corpus["Likes"].describe().round(2).to_dict(),
        "likes_cero": float((corpus["Likes"] == 0).mean()),
        "solo_simbolos": int(corpus["solo_simbolos"].sum()),
        "con_url_conservados": int(corpus["tenia_url"].sum()),
        "repeticion_tardia": int(corpus["repeticion_tardia"].sum()),
        "idioma_langdetect": {str(k): int(v) for k, v in Idioma.items()},
        "idioma_grupo": {
            str(k): int(v) for k, v in corpus["idioma"].map(grupo_idioma).value_counts().items()
        },
        "idioma_archivo": {str(k): int(v) for k, v in archivo.value_counts().items()},
        "acuerdo_idioma": _acuerdo_idioma(corpus),
        "etiqueta_conteo": {str(k): int(v) for k, v in etiq["categoria"].value_counts().items()},
        "etiqueta_por_edicion": {
            str(anio): {str(pol): int(n) for pol, n in fila.items()}
            for anio, fila in tabla.iterrows()
        },
        "asociacion_edicion_etiqueta": asociacion,
        "longitud_por_etiqueta": {
            str(k): v.round(1).to_dict()
            for k, v in etiq.groupby("categoria")["n_caracteres"].describe().iterrows()
        },
        "likes_por_etiqueta": {
            str(k): v.round(2).to_dict()
            for k, v in etiq.groupby("categoria")["Likes"].describe().iterrows()
        },
        "kruskal_longitud": _kw("n_caracteres"),
        "kruskal_likes": _kw("Likes"),
        "informacion_mutua": {str(k): float(v) for k, v in ranking.items()},
        "concentracion_top_10pct_videos": float(por_video.nlargest(top10).sum() / len(corpus)),
        "n_videos_top_10pct": top10,
        "mediana_comentarios_por_video": float(por_video.median()),
        "fuera_n": int(len(fuera)),
        "fuera_por_edicion": {
            str(k): int(v) for k, v in fuera["Año_Edición"].value_counts().sort_index().items()
        },
        "fuera_por_idioma": {str(k): int(v) for k, v in fuera["idioma"].value_counts().items()},
        "fuera_por_idioma_grupo": {
            str(k): int(v) for k, v in fuera["idioma"].map(grupo_idioma).value_counts().items()
        },
        "fuera_por_video": [
            {"video": str(video), "n": int(n)}
            for video, n in fuera["Video"].value_counts().items()
        ],
        "tass_n": int(len(tass)),
        "tass_por_polaridad": {str(k): int(v) for k, v in tass["polaridad"].value_counts().items()},
        "tass_por_split": {str(k): int(v) for k, v in tass["split"].value_counts().items()},
        "tass_por_pais_polaridad": {
            PAISES.get(pais, pais): {str(pol): int(n) for pol, n in fila.items()}
            for pais, fila in pd.crosstab(tass["pais"], tass["polaridad"]).reindex(columns=ORDEN_POLARIDAD).iterrows()
        },
        "tass_longitud": tass["texto_normalizado"].str.len().describe().round(1).to_dict(),
        "tass_filas_id_colision": int(tass["id_colision"].sum()),
        "tass_ids_colision": int(tass.loc[tass["id_colision"], "id"].nunique()),
        "tass_textos_duplicados": int(tass["texto_normalizado"].duplicated().sum()),
        "tokens": {
            pol: {str(k): int(v) for k, v in _tokens(etiq.loc[etiq["categoria"].eq(pol), "texto_normalizado"]).items()}
            for pol in ("P", "N")
        },
    }



def _guardar_ranking(ranking: pd.Series, fig_dir: Path) -> None:
    nombres = {
        "n_caracteres": "Caracteres",
        "n_palabras": "Palabras",
        "Likes": "Likes",
        "n_emojis": "Emojis",
        "n_exclamaciones": "Exclamaciones",
        "n_interrogaciones": "Interrogaciones",
        "n_menciones": "Menciones",
        "n_hashtags": "Hashtags",
        "ratio_mayusculas": "Proporción de mayúsculas",
        "Año_Edición": "Edición",
    }
    serie = ranking.sort_values()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.barh([nombres.get(i, i) for i in serie.index], serie.values, color="#264653")
    ax.set_title("Información mutua con la polaridad humana")
    ax.set_xlabel("Información mutua (nats)")
    _guardar(fig, fig_dir / "07_informacion_mutua.png")


def _guardar_tokens(tokens: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, pol, titulo in zip(axes, ("P", "N"), ("Positivos", "Negativos")):
        serie = pd.Series(tokens[pol]).sort_values()
        ax.barh(serie.index, serie.values, color=COLOR_POLARIDAD[pol])
        ax.set_title(titulo)
        ax.set_xlabel("Apariciones")
    fig.suptitle("Términos frecuentes en la muestra etiquetada", y=1.02)
    _guardar(fig, fig_dir / "08_terminos_por_polaridad.png")


def generar(corpus: pd.DataFrame, tass: pd.DataFrame, fuera: pd.DataFrame, fig_dir: Path) -> dict:
    resumen = construir_resumen(corpus, tass, fuera)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figuras que no dependen del resumen completo se dibujan aquí, y el
    # ranking usa el valor ya calculado para no detectar el idioma dos veces.
    conteo = corpus["Año_Edición"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    barras = ax.bar(
        conteo.index.astype(str),
        conteo.values,
        color=[COLOR_EDICION[int(a)] for a in conteo.index],
        width=0.65,
    )
    ax.bar_label(barras, padding=3)
    ax.set_title("Comentarios del corpus analítico por edición")
    ax.set_xlabel("Edición de Rock al Parque")
    ax.set_ylabel("Comentarios")
    ax.set_ylim(0, conteo.max() * 1.15)
    _guardar(fig, fig_dir / "01_comentarios_por_edicion.png")

    etiq = corpus[corpus["fuente_etiqueta"].eq("humana")]
    tabla = pd.crosstab(etiq["Año_Edición"], etiq["categoria"]).reindex(columns=ORDEN_POLARIDAD)
    props = tabla.div(tabla.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(props.index))
    ancho = 0.24
    for i, pol in enumerate(ORDEN_POLARIDAD):
        vals = props[pol].to_numpy()
        ax.bar(x + (i - 1) * ancho, vals, width=ancho, color=COLOR_POLARIDAD[pol], label=ETIQUETA_POLARIDAD[pol])
        for xi, valor in zip(x + (i - 1) * ancho, vals):
            ax.text(xi, valor + 0.015, f"{valor:.0%}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(props.index.astype(str))
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Polaridad de la muestra etiquetada, por edición")
    ax.set_xlabel("Edición")
    ax.set_ylabel("Porcentaje dentro de la edición")
    ax.legend(frameon=False, ncols=3)
    _guardar(fig, fig_dir / "02_polaridad_muestra_por_edicion.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    sns.boxplot(
        data=etiq, x="categoria", y="n_caracteres", order=ORDEN_POLARIDAD,
        hue="categoria", hue_order=ORDEN_POLARIDAD, palette=COLOR_POLARIDAD,
        legend=False, ax=ax, showfliers=False,
    )
    ax.set_title("Largo del comentario según la etiqueta humana")
    ax.set_xlabel("Polaridad")
    ax.set_ylabel("Caracteres (sin valores extremos en la escala)")
    _guardar(fig, fig_dir / "03_longitud_por_polaridad.png")

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    mensual = corpus.copy()
    mensual["mes"] = mensual["Fecha_Comentario"].dt.to_period("M").dt.to_timestamp()
    for edicion, color in COLOR_EDICION.items():
        serie = mensual.loc[mensual["Año_Edición"].eq(edicion)].groupby("mes").size()
        ax.plot(serie.index, serie.values, marker="o", ms=3.5, color=color, label=str(edicion))
    ax.set_title("Cuándo se publicaron los comentarios, según la edición del video")
    ax.set_xlabel("Mes del comentario")
    ax.set_ylabel("Comentarios")
    ax.set_xlim(pd.Timestamp("2023-10-01"), pd.Timestamp("2026-10-01"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(title="Edición", frameon=False)
    fig.autofmt_xdate()
    _guardar(fig, fig_dir / "04_comentarios_en_el_tiempo.png")

    pais_orden = ["es", "mx", "pe", "uy", "cr"]
    tass_tabla = pd.crosstab(tass["pais"], tass["polaridad"]).reindex(index=pais_orden, columns=ORDEN_POLARIDAD)
    tass_props = tass_tabla.div(tass_tabla.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(tass_props))
    left = np.zeros(len(tass_props))
    for pol in ORDEN_POLARIDAD:
        vals = tass_props[pol].to_numpy()
        ax.barh(y, vals, left=left, color=COLOR_POLARIDAD[pol], label=ETIQUETA_POLARIDAD[pol], height=0.62)
        left = left + vals
    ax.set_yticks(y)
    ax.set_yticklabels([PAISES[p] for p in tass_props.index])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Polaridad de TASS 2020 por país")
    ax.set_xlabel("Porcentaje dentro del país")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    _guardar(fig, fig_dir / "05_tass_polaridad_por_pais.png")

    idioma = corpus["idioma"].map(grupo_idioma).value_counts()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    barras = ax.barh(idioma.index.astype(str)[::-1], idioma.values[::-1], color="#264653")
    ax.bar_label(barras, padding=3)
    ax.set_title("Idioma detectado en el corpus analítico")
    ax.set_xlabel("Comentarios")
    _guardar(fig, fig_dir / "06_idioma_detectado.png")

    _guardar_ranking(pd.Series(resumen["informacion_mutua"]), fig_dir)
    _guardar_tokens(resumen["tokens"], fig_dir)
    return resumen


def _acuerdo_idioma(corpus: pd.DataFrame) -> dict:
    """Compara langdetect con la etiqueta de idioma ya guardada en Sin_etiqueta.xlsx."""
    mapa = {
        "Español": "es",
        "Español (con regionalismos colombianos)": "es",
        "Inglés": "en",
    }
    sin = corpus[corpus["Idioma_Detectado"].notna()].copy()
    sin["referencia"] = sin["Idioma_Detectado"].map(mapa)
    comparables = sin[sin["referencia"].notna() & sin["idioma"].isin(["es", "en"])]
    if comparables.empty:
        return {"n": 0, "tasa": None}
    return {
        "n": int(len(comparables)),
        "tasa": float((comparables["referencia"] == comparables["idioma"]).mean()),
    }


def guardar_json(resumen: dict, ruta: Path) -> None:
    def _default(valor):
        if isinstance(valor, (np.integer,)):
            return int(valor)
        if isinstance(valor, (np.floating,)):
            return float(valor)
        raise TypeError(f"No se puede serializar {type(valor)}")

    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2, default=_default),
        encoding="utf-8",
    )
