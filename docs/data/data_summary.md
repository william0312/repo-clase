# Reporte de Datos

Resultados del preprocesamiento y del análisis exploratorio. Las cifras y las figuras salen de `scripts/preprocessing/main.py` y `scripts/eda/main.py` sobre los archivos congelados en `data/raw/`. Las pruebas de la limpieza están en `tests/test_preprocesar.py`.

El corpus analítico tiene **2.542 comentarios** de YouTube (586 con etiqueta humana y 1.956 sin ella), de 109 videos y 2.231 autores, entre el 9 de noviembre de 2023 y el 13 de septiembre de 2026. TASS 2020, el corpus de entrenamiento, queda en **7.244 tuits**.

## Resumen general de los datos

Hay dos poblaciones con funciones distintas. YouTube es el dominio del festival: de ahí sale la comparación entre ediciones. TASS es un corpus externo de tuits en español, con las mismas etiquetas (`P`, `NEU`, `N`), y sirve para entrenar. No se mezclan en una sola tabla.

| Corpus | Filas | Qué representa |
|---|---:|---|
| YouTube, corpus completo | 2.706 | Todo lo recolectado |
| YouTube, corpus analítico | 2.542 | Partición de trabajo ya limpia |
| Muestra etiquetada | 586 | Polaridad asignada a mano |
| Sin etiqueta | 1.956 | Se clasificará con el modelo |
| TASS 2020 | 7.244 | Entrenamiento (`train` 4.802, `dev` 2.442) |

Comentarios analíticos por edición del video:

| Edición | Comentarios | Videos | Comentarios por video |
|---|---:|---:|---:|
| 2023 | 781 | 27 | 28,9 |
| 2024 | 1.101 | 41 | 26,9 |
| 2025 | 660 | 41 | 16,1 |

2024 aporta el 43,3 % del corpus. 2023 tiene menos videos y más comentarios por video; 2025 llena menos el tope de 100 comentarios por video. La mediana de comentarios por video es 14, y los 11 videos con más comentarios (el 10 % de los videos) concentran el 37,9 % de los textos. El corpus no depende de un solo video, y tampoco está repartido de manera uniforme.

![Comentarios por edición](figures/01_comentarios_por_edicion.png)

El texto es corto. La mediana es de 56 caracteres y 10 palabras; la media sube a 89,5 caracteres porque la cola es larga (máximo 1.323 caracteres y 249 palabras). El 31,8 % de los comentarios tiene cero likes. La mediana de likes es 1 y el máximo es 136.

## Resumen de calidad de los datos

### Cobertura de la partición

De los 2.706 comentarios recolectados, 158 no están ni en la muestra etiquetada ni en el archivo sin etiqueta. Esos 158 se guardan en `fuera_de_particion.csv` y no entran al corpus analítico. No los excluye una regla de idioma: 85 se detectan como español, 33 son demasiado cortos para detectarlo, 22 están en inglés y 18 en otros idiomas.

Cien de esos 158 pertenecen a un solo video, *Las canciones que AMAN EN SECRETO los Rockeros | Rock al parque 2024*. Es un video de gustos de la audiencia, así que su ausencia es un hueco de cobertura del corpus, no un comentario basura. Otros 30 son comentarios, en su mayoría en otros idiomas, del video de Overkill en 2023. El resto se reparte en siete videos que sí tienen otros comentarios dentro de la partición.

### Limpieza aplicada

| Paso | Sale | Quedan |
|---|---:|---:|
| Corpus completo | — | 2.706 |
| Fuera de la partición anotada | 158 | 2.548 |
| Texto vacío | 1 | 2.547 |
| Comentario que era solo una URL | 2 | 2.545 |
| Misma persona, mismo video y mismo texto, dentro de 5 minutos | 3 | 2.542 |

No había identificadores de comentario duplicados ni likes negativos. Había un comentario nulo, y es el registro vacío que sale en la tabla. En este corpus no aparecieron entidades HTML; el paso de decodificación igual corre, porque es barato y deja la limpieza cerrada.

Catorce comentarios de la partición contenían una URL. Doce tenían texto además del enlace y se conservan, ya sin la URL. Solo se eliminan los dos que no decían nada más. Las menciones y los hashtags se quedan. Una repetición idéntica publicada 14 días después no entra en la ventana de cinco minutos: queda marcada en `repeticion_tardia` y se conserva.

La muestra etiquetada no pierde filas. Las seis exclusiones de calidad caen todas en los comentarios sin etiqueta (1.962 − 6 = 1.956).

Las fechas de `Con_etiqueta.xlsx` están enmascaradas (`##########`) y una parte de `Sin_etiqueta.xlsx` también. Unirse al corpus completo por `Comentario_ID` recupera las 2.542 fechas, sin nulos. Esas fechas son las que usa el análisis.

### Idioma

`langdetect`, con semilla fija y sin clasificar textos de menos de 25 caracteres, reparte el corpus analítico así:

| Grupo | Comentarios | % |
|---|---:|---:|
| Español | 1.807 | 71,1 |
| Indeterminado (texto corto) | 522 | 20,5 |
| Otro idioma | 149 | 5,9 |
| Inglés | 64 | 2,5 |

![Idioma detectado](figures/06_idioma_detectado.png)

El archivo sin etiqueta ya traía una revisión propia: 1.731 español, 136 español con regionalismos colombianos, 53 solo emojis o símbolos y 36 inglés. Donde las dos fuentes alcanzan a decir español o inglés (1.430 comentarios), coinciden en el 98,1 %. Los 64 comentarios sin ninguna letra (`solo_simbolos`) se quedan: un emoji puede ser una valoración, y RoBERTuito los usa. El inglés se queda marcado, no se borra. Son pocos y el modelo en español va a clasificarlos mal si no se tratan aparte en la fase de modelado.

### TASS

TASS no trae celdas vacías después de la carga. Sí trae dos problemas de identificador.

Un mismo tuit está en `train` con etiqueta `P` y en `dev` con etiqueta `NEU` (id `770453393714348032`). La copia de `dev` sale del corpus. Si se quedara, ese texto se evaluaría después de haber sido visto en el entrenamiento, y además con otra etiqueta. Otro id de México aparece dos veces en `train` con textos y polaridades distintos. No hay criterio para borrar uno, así que las dos filas se conservan y `id_colision` queda en verdadero. Quedan además 5 textos repetidos con ids distintos; se conservan, porque un tuit puede estar repetido de verdad.

El tuit más largo mide 2.588 caracteres, muy por encima de un tuit normal. Es un caso extremo, no un error de lectura, y conviene mirarlo cuando se trunque la entrada de los modelos.

## Variable objetivo

En YouTube la variable objetivo es `categoria`: `P` (positivo), `NEU` (neutro) y `N` (negativo). Solo existe para los 586 comentarios anotados a mano. Los otros 1.956 no tienen etiqueta todavía; ponerles una es el trabajo de la fase de modelado. En TASS la variable es `polaridad`, con los mismos tres valores, y está completa.

La muestra de YouTube está desbalanceada hacia el positivo:

| Etiqueta | Comentarios | % |
|---|---:|---:|
| P | 327 | 55,8 |
| N | 139 | 23,7 |
| NEU | 120 | 20,5 |

El neutro es la clase más pequeña. Es también la más ambigua de anotar, y es la que más riesgo tiene de quedar con un F1 bajo.

Dentro de cada edición la mezcla cambia:

| Edición | Etiquetados | P | NEU | N |
|---|---:|---:|---:|---:|
| 2023 | 169 | 108 (63,9 %) | 40 (23,7 %) | 21 (12,4 %) |
| 2024 | 196 | 80 (40,8 %) | 53 (27,0 %) | 63 (32,1 %) |
| 2025 | 221 | 139 (62,9 %) | 27 (12,2 %) | 55 (24,9 %) |

![Polaridad de la muestra por edición](figures/02_polaridad_muestra_por_edicion.png)

En la muestra, 2023 y 2025 son mayoritariamente positivas. En 2024 el positivo baja a 40,8 % y el negativo sube a 32,1 %, y es el único año en que el negativo supera al neutro. Un chi-cuadrado de independencia sobre esta tabla da χ² = 39,3 con 4 grados de libertad, p = 6,1 × 10⁻⁸ y V de Cramér = 0,18. La asociación existe y es pequeña.

Esta prueba no responde todavía la pregunta de negocio. La muestra no es probabilística y no cubre las ediciones en la misma proporción: está etiquetado el 21,6 % de 2023, el 17,8 % de 2024 y el 33,5 % de 2025. El contraste definitivo se calcula cuando el modelo etiquete los 1.956 comentarios restantes.

TASS tiene el desbalance al revés. De 7.244 tuits, 2.836 son negativos (39,1 %), 2.315 neutros (32,0 %) y 2.093 positivos (28,9 %). Un modelo entrenado ahí aprende un mundo donde lo negativo es lo más común, y el festival etiquetado a mano es un mundo donde lo positivo es lo más común. Esa diferencia de dominio es el riesgo principal del modelado.

![Polaridad de TASS por país](figures/05_tass_polaridad_por_pais.png)

La mezcla tampoco es la misma entre países. En Perú el neutro es el 55,2 % (808 de 1.464). En México el negativo es el 50,5 % (757 de 1.500). Entrenar con todos los países juntos es razonable por tamaño, y hay que medir después si el modelo se comporta igual sobre los comentarios de YouTube.

## Variables individuales

**Edición.** Entero con tres valores. En el corpus analítico pesa más 2024 (1.101) que 2023 (781) y 2025 (660). No es una medida de asistencia: es el resultado de buscar hasta 50 videos por año y hasta 100 comentarios por video.

**Fechas.** Cada edición concentra los comentarios en un mes y después deja una cola larga, que llega hasta septiembre de 2026. Noviembre de 2023 reúne 488 comentarios de esa edición (62,5 %), noviembre de 2024 reúne 681 (61,9 %) y junio de 2025 reúne 290 (43,9 %). Comparar ediciones por el total de comentarios mezcla el tamaño de la recolección con la recepción. La comparación que le sirve a IDARTES es la de la mezcla de polaridad, no la de los conteos.

![Comentarios en el tiempo](figures/04_comentarios_en_el_tiempo.png)

**Texto.** Corto, con cola a la derecha. 522 comentarios (20,5 %) no llegan a 25 caracteres y el detector de idioma los deja como indeterminados. 64 no tienen letras. Para TF-IDF, `texto_tfidf` pasa el texto a minúsculas y le quita menciones y puntuación. Para los transformadores se usa `texto_normalizado`, que conserva mayúsculas, emojis, menciones y hashtags.

**Likes.** Entero, de 0 a 136, con 31,8 % de ceros y mediana 1. Es una variable inflada en cero. No se recortan los valores altos: 136 likes es un comentario visible, no un error de captura.

**Idioma, emojis, URL, menciones y hashtags.** Quedan descritos en la sección de calidad. Son rasgos del registro, no predictores que vayan a reemplazar el texto.

## Ranking de variables

El texto no es una tabla de columnas numéricas, así que este ranking no usa componentes principales ni una regresión sobre el comentario crudo. Sobre los 586 comentarios etiquetados se midió la información mutua entre la polaridad humana y diez rasgos de superficie. La semilla es 0. La edición entra como variable discreta.

| Rasgo | Información mutua |
|---|---:|
| Exclamaciones | 0,058 |
| Emojis | 0,045 |
| Interrogaciones | 0,041 |
| Edición | 0,036 |
| Número de palabras | 0,035 |
| Hashtags | 0,022 |
| Likes | 0,006 |
| Caracteres, menciones, proporción de mayúsculas | 0,000 |

![Información mutua](figures/07_informacion_mutua.png)

Todos los valores son bajos. El largo, los likes y las mayúsculas no alcanzan para clasificar la polaridad. La edición aporta algo, y es coherente con la tabla de la muestra, pero no sustituye lo que dice el comentario. El ranking justifica el camino previsto: TF-IDF y los modelos de lenguaje trabajan sobre el texto, no sobre los metadatos del video.

Los términos más repetidos de la muestra, ya sin palabras funcionales, muestran dónde está la señal. En los positivos mandan palabras de valoración (`gracias` 50, `chimba` 23, `excelente` 20, `gran` 21, `grande` 18). En los negativos aparece `sonido` (15), `falta` (8), `vocalista` (6) y `mierda` (6). Parte de la crítica escrita habla del sonido y de la ejecución, no solo de si la banda gustó. `charlie` (25) en los positivos es el nombre de un video concreto, así que también hay concentración temática: la lista mezcla palabras de sentimiento con palabras del cartel. Los conteos no se comparan entre paneles, porque hay 327 positivos y 139 negativos.

![Términos por polaridad](figures/08_terminos_por_polaridad.png)

## Relación entre variables explicativas y variable objetivo

**Edición y polaridad.** Es la relación que importa, y queda medida en la sección de la variable objetivo: V de Cramér = 0,18 sobre la muestra humana. 2024 concentra más negativos. La prueba sobre el corpus completo espera a que el modelo etiquete el resto.

**Largo y polaridad.** Las medianas son 60 caracteres en positivo, 51,5 en neutro y 68 en negativo. Un Kruskal-Wallis da H = 5,18 y p = 0,075. No hay una diferencia clara de largo entre clases. Los comentarios negativos no son, en esta muestra, sistemáticamente más largos. La figura oculta los puntos extremos para que se vean los cuartiles; el máximo de la muestra etiquetada es 629 caracteres, en un positivo.

![Largo por polaridad](figures/03_longitud_por_polaridad.png)

**Likes y polaridad.** Las medianas son 2 en positivo y 1 en neutro y en negativo. Las medias sí se separan: 5,0 en positivo, 5,2 en neutro y 2,1 en negativo. Kruskal-Wallis da H = 18,4 y p = 1,0 × 10⁻⁴. La diferencia es detectable y pequeña: los comentarios muy likeados casi no caen en negativo, y por eso la media del negativo baja, mientras la mediana sigue en 1. La información mutua de los likes es 0,006. Los likes no sirven como atajo de la polaridad.

## Conclusiones

1. El corpus de trabajo reproducible tiene 2.542 comentarios. 586 ya tienen etiqueta humana y 1.956 quedan para el modelo. La limpieza saca 6 registros de la partición anotada y deja constancia de los 158 que nunca entraron en ella, incluido un video entero de 100 comentarios sobre gustos del público.
2. La muestra humana es positiva en 2023 (63,9 %) y en 2025 (62,9 %), y bastante menos en 2024 (40,8 % positivo, 32,1 % negativo). La asociación con la edición es pequeña (V = 0,18). Confirmarla sobre los tres años completos es la tarea de la fase siguiente, porque la muestra no cubre las ediciones en la misma proporción.
3. Los metadatos no clasifican el sentimiento. El largo no se separa por clase, y los likes apenas mueven la mediana de 1 a 2. La señal está en las palabras: valoración en los positivos, y en los negativos una presencia visible de quejas sobre el sonido.
4. TASS, donde el modelo va a entrenarse, es mayoritariamente negativo (39,1 %) y el neutro cambia mucho entre países (55,2 % en Perú, 18,1 % en México). El festival etiquetado es mayoritariamente positivo (55,8 %). Hay que evaluar el modelo sobre la muestra de YouTube y no dar por buena la métrica interna de TASS.
5. Conviene no perder de vista, al modelar, los 64 comentarios en inglés, los 64 que son solo símbolos y los 522 demasiado cortos para detectar el idioma. Son pocos en proporción, y son justo los casos en los que un clasificador de español se equivoca con más facilidad.
