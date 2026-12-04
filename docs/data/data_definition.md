# Definición de los datos

## Origen de los datos

El proyecto combina dos fuentes textuales con funciones distintas:

1. **Comentarios públicos de YouTube sobre Rock al Parque (2023, 2024 y 2025).** Se recuperaron mediante la YouTube Data API v3 con un procedimiento homogéneo por edición: búsqueda de hasta 50 videos ordenados por número de visualizaciones, conservación de los videos cuyo título referencia explícitamente el festival y el año, y extracción de hasta 100 comentarios públicos por video. El resultado se congeló en tres archivos de Excel alojados en Google Drive.
2. **TASS 2020 (corpus externo etiquetado en español).** Se usa como conjunto de entrenamiento y comparación de los modelos de sentimiento. Se distribuye como un ZIP con archivos TSV por país (`es`, `cr`, `mx`, `pe`, `uy`) y por partición (`train`, `dev`).

Los archivos se versionan de forma congelada: cada descarga se verifica con SHA-256 para garantizar que todas las etapas del análisis usan exactamente la misma versión. Los identificadores de Google Drive y los checksums están en `scripts/data_acquisition/main.py`.

## Especificación de los scripts para la carga de datos

| Script | Función |
|---|---|
| `scripts/data_acquisition/main.py` | Descarga los insumos desde Google Drive, verifica SHA-256, descomprime los ZIP y carga los corpus en DataFrames. |
| `scripts/data_acquisition/main.py --resumen` | Imprime dimensiones, distribución por edición y distribución de etiquetas. |
| `scripts/preprocessing/main.py` | Normaliza el texto, aplica las exclusiones auditadas y escribe el corpus analítico y TASS en `data/processed/`. |
| `scripts/eda/main.py` | Calcula los estadísticos del reporte y guarda las figuras en `docs/data/figures/`. |

Comandos:

```bash
pip install gdown openpyxl pandas langdetect matplotlib seaborn scikit-learn
python scripts/data_acquisition/main.py --data-dir data/raw
python scripts/preprocessing/main.py
python scripts/eda/main.py
```

El script falla de forma explícita si un archivo descargado no coincide con el checksum registrado, de modo que una versión alterada nunca pasa desapercibida.

## Referencias a rutas o bases de datos origen y destino

### Rutas de origen de datos

| Insumo | Archivo | Origen | Destino local |
|---|---|---|---|
| Corpus completo | `dataframe_df.xlsx` | Google Drive (ID en el script) | `data/raw/dataframe_df.xlsx` |
| Muestra etiquetada | `Con_etiqueta.xlsx` | Google Drive | `data/raw/Con_etiqueta.xlsx` |
| Comentarios sin etiqueta | `Sin_etiqueta.xlsx` | Google Drive | `data/raw/Sin_etiqueta.xlsx` |
| TASS 2020 | `Task1-train-dev.zip` | Google Drive | `data/raw/tass/{train,dev}/*.tsv` |

### Estructura de los archivos de origen

- Los tres corpus de Rock al Parque son libros de Excel con una sola hoja y una fila por comentario; cada fila incluye metadatos del video y del comentario (ver `data_dictionary.md`).
- TASS 2020 son archivos TSV sin encabezado, con tres columnas: identificador, texto y polaridad (`N`, `NEU`, `P`).

### Verificación de integridad (versiones congeladas)

| Archivo | Filas | Columnas | SHA-256 |
|---|---|---|---|
| `dataframe_df.xlsx` | 2.706 | 9 | `e0075809db4894bd5c6557b4d8de30c979b86428e5042c96cb026119634bc55d` |
| `Con_etiqueta.xlsx` | 586 | 10 | `68c543f762a188bca7210a83a5d437701749183b1c7f42e0b79c907fe0e8d54d` |
| `Sin_etiqueta.xlsx` | 1.962 | 10 | `98160918dadbf3867e12c4c2d15198cb954448c3a90a45687b74e4f83476a151` |
| `Task1-train-dev.zip` | — | — | `359388d8108b79bd35b02ed5b4cb442935e5e87c992e3db0db5f19af189e99bf` |

### Base de datos de destino

No se utiliza un motor de base de datos. El destino es el sistema de archivos local. `data/raw/` guarda los insumos congelados y `data/processed/` los CSV del corpus analítico (`corpus_analitico.csv`), de TASS (`tass.csv`), de los comentarios que no entraron a la partición (`fuera_de_particion.csv`) y de las exclusiones. Esas carpetas no se versionan: se reconstruyen con los scripts. Las figuras del reporte sí se versionan, en `docs/data/figures/`.

## Procedimientos de transformación y limpieza

La implementación está en `src/rockalparque/` y se ejecuta con `scripts/preprocessing/main.py`. Las fechas se toman siempre de `dataframe_df.xlsx`: en `Con_etiqueta.xlsx` vienen enmascaradas (`##########`) y en `Sin_etiqueta.xlsx` están mezcladas con el mismo enmascaramiento.

El corpus analítico es la partición ya congelada, es decir la unión de la muestra etiquetada y los comentarios sin etiqueta. Los 158 comentarios del corpus completo que no están en ninguno de esos dos archivos se guardan aparte (`fuera_de_particion.csv`) y no entran al análisis. No hay una regla de idioma que los recupere: 100 pertenecen a un solo video y 85 se detectan como español. El detalle está en el reporte.

Sobre los 2.548 comentarios de la partición:

1. Normalizar el texto: decodificar entidades HTML, reemplazar espacios duros y colapsar blancos. Se conserva el uso de mayúsculas.
2. Quitar URLs. Se conservan el resto del comentario, las menciones y los hashtags. Si después de quitar la URL no queda texto, el registro sale (2 comentarios que eran solo un enlace). Otros 12 comentarios tenían URL y texto: se quedan, sin el enlace.
3. Eliminar el comentario vacío (1 registro).
4. Eliminar la repetición del mismo video, autor y texto publicada dentro de los cinco minutos siguientes (3 registros). Se conserva la más antigua. Una cuarta repetición idéntica, 14 días después, se marca en `repeticion_tardia` y se conserva.
5. Construir `texto_tfidf` (minúsculas, sin menciones ni puntuación) para la línea base posterior, y rasgos de superficie: largo, palabras, emojis, signos, menciones, hashtags y proporción de mayúsculas.
6. Detectar idioma con `langdetect` (semilla fija). Por debajo de 25 caracteres el idioma queda como indeterminado.

Ningún comentario de la muestra etiquetada sale en estos pasos. El corpus analítico queda en **2.542 comentarios: 586 con etiqueta humana y 1.956 sin etiqueta**. El project charter estimaba 2.530 y 580 etiquetas; esa cifra correspondía a una depuración anterior que no está en el repositorio. El conteo reproducible es el de este script.

En TASS se aplica la misma normalización. Un tuit está a la vez en `train` (etiqueta `P`) y en `dev` (etiqueta `NEU`); se retira la copia de `dev` para que no se filtre en la evaluación. Otro id aparece dos veces en `train` con textos distintos y se conservan las dos filas, marcadas en `id_colision`. TASS queda en 7.244 tuits.


