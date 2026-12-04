# Diccionario de datos

Convenciones: `str` = texto; `int` = entero; `datetime` = fecha y hora. Los conteos corresponden a la versión congelada verificada con SHA-256 (ver `data_definition.md`).

## Base de datos 1 — Corpus completo de Rock al Parque (`dataframe_df.xlsx`)

2.706 filas × 9 columnas. Un registro por comentario público de YouTube.

| Variable | Descripción | Tipo | Rango / valores | Fuente |
|---|---|---|---|---|
| `Año_Edición` | Edición del festival a la que se asocia el video | int | 2023, 2024, 2025 | YouTube Data API |
| `Video_ID` | Identificador del video de YouTube | str | 11 caracteres | YouTube Data API |
| `Video` | Título del video | str | Texto libre | YouTube Data API |
| `Fecha_Video` | Fecha y hora de publicación del video | datetime | 2023-11-09 a 2025-07-24 | YouTube Data API |
| `Comentario_ID` | Identificador del comentario | str | Único por comentario | YouTube Data API |
| `Autor` | Identificador público del autor | str | `@usuario` | YouTube Data API |
| `Comentario` | Texto del comentario | str | Texto libre; 1 nulo | YouTube Data API |
| `Fecha_Comentario` | Fecha y hora de publicación del comentario | datetime | 2023-11-09 a 2026-09-13 | YouTube Data API |
| `Likes` | Me gusta recibidos por el comentario | int | ≥ 0 | YouTube Data API |

Distribución por edición: 814 (2023), 1.212 (2024), 680 (2025). Videos únicos: 110. Autores únicos: 2.366.

## Base de datos 2 — Muestra etiquetada manualmente (`Con_etiqueta.xlsx`)

586 filas × 10 columnas. Subconjunto del corpus completo con etiqueta humana de polaridad.

| Variable | Descripción | Tipo | Rango / valores | Fuente |
|---|---|---|---|---|
| `Año_Edición` | Edición del festival | int | 2023, 2024, 2025 | Corpus completo |
| `Video_ID` | Identificador del video | str | 11 caracteres | Corpus completo |
| `Video` | Título del video | str | Texto libre | Corpus completo |
| `Fecha_Video` | Fecha del video | str | Fecha en formato local | Corpus completo |
| `Comentario_ID` | Identificador del comentario | str | Único | Corpus completo |
| `Autor` | Identificador público del autor | str | `@usuario` | Corpus completo |
| `Comentario` | Texto del comentario | str | Texto libre | Corpus completo |
| `Fecha_Comentario` | Fecha del comentario | str | Fecha en formato local | Corpus completo |
| `Likes` | Me gusta del comentario | int | ≥ 0 | Corpus completo |
| `categoria` | Polaridad asignada manualmente | str | `P` (positivo), `NEU` (neutro), `N` (negativo) | Anotación manual |

Distribución: 169 comentarios de 2023, 196 de 2024 y 221 de 2025. Etiquetas: `P` = 327, `N` = 139, `NEU` = 120.

Criterio de anotación: `P` expresa aprobación, satisfacción o valoración favorable; `N` expresa rechazo, crítica o valoración desfavorable; `NEU` corresponde a comentarios informativos, preguntas o menciones sin carga valorativa clara.

> Nota: en esta hoja las fechas están enmascaradas con el texto `##########`. No se pueden parsear. El preprocesamiento recupera `Fecha_Video` y `Fecha_Comentario` desde `dataframe_df.xlsx`, uniendo por `Comentario_ID`.

## Base de datos 3 — Comentarios sin etiqueta (`Sin_etiqueta.xlsx`)

1.962 filas × 10 columnas. Comentarios sin anotación humana, clasificados posteriormente con el modelo ajustado.

| Variable | Descripción | Tipo | Rango / valores | Fuente |
|---|---|---|---|---|
| `Año_Edición` | Edición del festival | int | 2023, 2024, 2025 | Corpus completo |
| `Video_ID` | Identificador del video | str | 11 caracteres | Corpus completo |
| `Video` | Título del video | str | Texto libre | Corpus completo |
| `Fecha_Video` | Fecha del video | str | Fecha en formato local o `##########` | Corpus completo |
| `Comentario_ID` | Identificador del comentario | str | Único | Corpus completo |
| `Autor` | Identificador público del autor | str | `@usuario` | Corpus completo |
| `Comentario` | Texto del comentario | str | Texto libre; 1 nulo | Corpus completo |
| `Fecha_Comentario` | Fecha del comentario | str | Fecha en formato local o `##########` | Corpus completo |
| `Likes` | Me gusta del comentario | int | ≥ 0 | Corpus completo |
| `Idioma_Detectado` | Idioma anotado en el archivo | str | `Español`, `Español (con regionalismos colombianos)`, `Solo emojis/símbolos`, `Inglés`, `Sin texto` | Revisión previa, no es la salida de `langdetect` |

> Nota: parte de las fechas de esta hoja también está enmascarada. La fecha de análisis sale del corpus completo.

## Base de datos 4 — TASS 2020 (`Task1-train-dev.zip` → `tass/`)

Archivos TSV sin encabezado, uno por país y partición. Se cargan con:

```python
pd.read_csv(ruta, sep="\t", header=None, names=["id", "texto", "polaridad"])
```

| Variable | Descripción | Tipo | Rango / valores | Fuente |
|---|---|---|---|---|
| `id` | Identificador del tuit | str | Numérico de 18 dígitos | TASS 2020 |
| `texto` | Texto del tuit | str | Texto libre en español | TASS 2020 |
| `polaridad` | Polaridad etiquetada | str | `N`, `NEU`, `P` | TASS 2020 |
| `split` | Partición de origen | str | `train`, `dev` | Nombre de carpeta |
| `pais` | Variedad de español | str | `es`, `cr`, `mx`, `pe`, `uy` | Nombre de archivo |

El campo `split` y `pais` se agregan al cargar; no están en el archivo original. La partición `test` no se distribuye en este ZIP: el conjunto de prueba se construye a partir de `dev`.

## Correspondencia entre etiquetas

| TASS 2020 | Muestra Rock al Parque | Significado |
|---|---|---|
| `P` | `P` | Positivo |
| `NEU` | `NEU` | Neutro |
| `N` | `N` | Negativo |

## Columnas que produce el preprocesamiento

Salen en `data/processed/corpus_analitico.csv`. La etiqueta humana sigue en `categoria` y solo está llena en las 586 filas de la muestra.

| Variable | Definición | Uso |
|---|---|---|
| `texto_normalizado` | Texto con HTML decodificado, blancos colapsados y URL eliminadas. Conserva mayúsculas, menciones, hashtags y emojis | RoBERTa / RoBERTuito y el análisis exploratorio |
| `texto_tfidf` | Minúsculas, sin menciones ni puntuación | Línea base TF-IDF + SVM |
| `fuente_etiqueta` | `humana` o `sin_etiqueta` | Separa la muestra anotada del resto |
| `idioma` | Código de `langdetect`, o `indeterminado` si el texto tiene menos de 25 caracteres | Diagnóstico de idioma |
| `n_caracteres`, `n_palabras` | Largo del texto normalizado | Exploración y ranking |
| `n_emojis`, `n_exclamaciones`, `n_interrogaciones` | Conteos sobre el texto ya normalizado, antes de pasar a minúsculas | Ranking de rasgos de superficie |
| `n_menciones`, `n_hashtags`, `tenia_url` | Presencia de marcas de red social y de un enlace ya retirado | Exploración |
| `ratio_mayusculas` | Proporción de letras en mayúscula | Ranking |
| `solo_simbolos` | El texto no tiene letras | Emojis y símbolos |
| `repeticion_tardia` | Mismo video, autor y texto, repetido después de cinco minutos | Auditoría; la fila se conserva |

En TASS (`data/processed/tass.csv`) se agregan `texto_normalizado`, `texto_tfidf` e `id_colision`. `polaridad_final` y las probabilidades por clase se calculan en la fase de modelado, cuando exista la predicción.
