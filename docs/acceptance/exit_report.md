# Informe de salida

## Resumen ejecutivo

El proyecto comparó la recepción digital de Rock al Parque 2023, 2024 y 2025 a partir de comentarios públicos de YouTube, para ofrecerle a IDARTES una evidencia complementaria a la asistencia y a las visualizaciones. La pregunta de negocio era si la mezcla de sentimiento cambió entre esas tres ediciones.

El modelo elegido es RoBERTuito ajustado primero con TASS 2020 y después con la muestra etiquetada del festival. En los 116 comentarios de dominio apartados antes del ajuste final alcanza exactitud de 81,90 % y F1 macro de 0,7588, por encima del criterio de 0,70 y de la línea base TF-IDF + regresión logística (F1 macro 0,4875 en los 586 comentarios etiquetados). Con ese modelo, la distribución del sentimiento en el corpus no presenta diferencias significativas entre ediciones: χ²(4) = 4,4373, p = 0,3501, V de Cramér = 0,0296.

La fase de aceptación midió los artefactos guardados, sin reentrenar, y dejó un perfil de referencia para comparar un modelo o un corpus futuro. El detalle numérico está en [evaluacion.md](../../reports/acceptance/evaluacion.md).

## Resultados del proyecto

### Entregables por fase

| Fase TDSP | Qué quedó | Dónde |
|---|---|---|
| Entendimiento del negocio | Pregunta, alcance, criterios de éxito y riesgos | `docs/business_understanding/project_charter.md` |
| Datos | Corpus congelado, diccionario y resumen. 2.542 comentarios analíticos, 586 con etiqueta humana | `docs/data/` |
| Modelado | Línea base reproducible y reporte del modelo final | `docs/modeling/` |
| Despliegue | Prototipo local: API en `127.0.0.1:8000` y clasificador por consola | `docs/deployment/deploymentdoc.md` |
| Aceptación | Evaluación de los artefactos, drift entre ediciones y este informe | `scripts/acceptance/evaluar.py`, `reports/acceptance/` |

El corpus de trabajo reproducible tiene 2.542 comentarios de YouTube (781 de 2023, 1.101 de 2024 y 660 de 2025), de los cuales 586 fueron etiquetados a mano (`Con_etiqueta.xlsx`: 169, 196 y 221 por edición). El entrenamiento externo usó TASS 2020, 7.244 tuits. Esas dos poblaciones no se mezclan: TASS entrena, YouTube es el dominio que se quiere describir.

### Evaluación del modelo final

Hay dos lecturas y no dicen lo mismo.

La lectura del modelado es la que responde al criterio de éxito. RoBERTuito se midió en 116 comentarios de Rock al Parque reservados antes del ajuste final: exactitud 0,8190 y F1 macro 0,7588 (N = 0,7451, NEU = 0,6000, P = 0,9313). RoBERTa-base-BNE y RoBERTuito sin el ajuste al festival se midieron en 118 tuits reservados de TASS (F1 macro 0,5947 y 0,6846). El detalle está en `docs/modeling/model_report.md`.

La lectura de aceptación carga los pesos ya guardados y los corre sobre los 586 comentarios etiquetados. No aparta de nuevo esos 116, así que para RoBERTuito el número incluye textos que entraron al ajuste. Sirve para vigilar el artefacto, no para reemplazar el 0,7588.

| Modelo | Conjunto | n | Exactitud | F1 macro | F1 N | F1 NEU | F1 P |
|---|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + regresión logística | 586 etiquetados, no vistos por este modelo | 586 | 0,5205 | 0,4875 | 0,4384 | 0,3742 | 0,6498 |
| RoBERTuito, prueba apartada del notebook | Dominio, no visto en el ajuste final | 116 | 0,8190 | 0,7588 | 0,7451 | 0,6000 | 0,9313 |
| RoBERTuito, artefacto guardado | 586 etiquetados, con solapamiento de entrenamiento | 586 | 0,7560 | 0,7201 | 0,7368 | 0,5631 | 0,8604 |

La regresión logística reproduce exactamente la cifra de `docs/modeling/baseline_models.md`. En su matriz, 95 positivos y 50 negativos caen en neutro. RoBERTuito, sobre los mismos 586, acierta 265 de 327 positivos y 91 de 139 negativos; el neutro sigue siendo la clase débil (87 aciertos de 120, F1 0,5631). Los dos modelos coinciden en el 58,1 % de los 2.542 comentarios. No son intercambiables: el prototipo usa RoBERTuito cuando los pesos están en disco y la regresión logística solo como respaldo.

Por edición, el F1 macro de RoBERTuito en la muestra etiquetada es 0,6349 (2023, n = 169), 0,7732 (2024, n = 196) y 0,7039 (2025, n = 221). No hay caída respecto a 2023.

### Resultados para el negocio

Sobre el corpus clasificado en el notebook (2.530 comentarios), la mezcla predicha queda así:

| Edición | n | % positivo | % neutro | % negativo |
|---|---:|---:|---:|---:|
| 2023 | 789 | 53,99 | 21,67 | 24,33 |
| 2024 | 1.098 | 52,09 | 21,13 | 26,78 |
| 2025 | 643 | 56,61 | 18,82 | 24,57 |

El chi-cuadrado de independencia no detecta una asociación entre edición y sentimiento: χ²(4) = 4,4373, p = 0,3501. La V de Cramér es 0,0296, un efecto muy pequeño. Para IDARTES, la recepción expresada en estos comentarios de YouTube se mantuvo estable y mayoritariamente positiva. Esa estabilidad no dice que el festival haya sido igual para quien asistió, ni atribuye el resultado a la programación, el sonido o la logística.

La prueba de chi-cuadrado proviene de la corrida del notebook. El corpus reproducible de este repositorio tiene 2.542 comentarios. La diferencia está documentada en `docs/modeling/model_report.md` y no cambia la lectura.

### Drift entre ediciones

`scripts/acceptance/evaluar.py` compara 2024 y 2025 contra 2023 con el PSI. Por debajo de 0,10 el cambio se trata como estable, entre 0,10 y 0,25 como moderado, y desde 0,25 como alto.

Los rasgos del texto (largo, palabras, emojis, mayúsculas, exclamaciones e interrogaciones), medidos en los 2.542 comentarios, quedan todos por debajo de 0,10. La forma de escribir no cambió de un año a otro. Las predicciones de los dos modelos sobre el corpus completo también se mantienen: el PSI de RoBERTuito es 0,0028 en 2024 y 0,0031 en 2025.

Lo que sí cambia es la mezcla de la muestra anotada a mano. En 2023, de 169 comentarios etiquetados, 108 son positivos y 21 negativos (12 % negativo, 64 % positivo). En 2024, de 196, hay 63 negativos y 80 positivos (32 % negativo, 41 % positivo). Ese PSI es 0,2954. En 2025 el PSI contra 2023 es 0,1624. Describe la composición de los 586 comentarios que una persona etiquetó, no los 2.542 del corpus.

Los modelos que ya están se evalúan sin argumentos extra. El script carga `models/sentimiento_logreg.joblib` y `models/robertuito_entrenado`, los mide en los 586 comentarios etiquetados y escribe `reports/acceptance/evaluacion.md`:

```bash
python scripts/acceptance/evaluar.py
```

Esa corrida también guarda `reports/acceptance/referencia.json`, la foto de estos dos modelos. Un modelo distinto, o el mismo sobre comentarios de otra edición, se compara contra esa foto:

```bash
python scripts/acceptance/evaluar.py \
  --referencia reports/acceptance/referencia.json \
  --robertuito models/robertuito_nuevo
```

Sin `--actualizar-referencia`, la foto original no se reemplaza. `models/robertuito_nuevo` tiene que existir; si no, ese segundo comando no tiene un modelo que evaluar.

## Lecciones aprendidas

El cuello de botella fue la clase neutra y el tamaño de la muestra etiquetada. Comentarios informativos, preguntas por una canción o menciones de un horario no tienen una polaridad clara, y el F1 del neutro queda en 0,60 en la prueba apartada y en 0,56 sobre los 586. No se midió el acuerdo entre anotadores. Con 586 etiquetas, el ruido de esa definición pesa más que cualquier ajuste fino de hiperparámetros.

TASS 2020 entrena bien la tarea general y mal el vocabulario del festival. La mejor línea base pasa de F1 macro 0,5260 en TASS a 0,4875 en Rock al Parque. El segundo ajuste, con los comentarios del dominio, es el que lleva a RoBERTuito por encima de 0,70. Un corpus externo grande no sustituye unas pocas etiquetas del dominio, y unas pocas etiquetas del dominio no alcanzan para declarar el modelo cerrado.

La muestra etiquetada no tiene la misma mezcla cada año, aunque los comentarios completos sí se parecen. Usar los 586 como si fueran una muestra homogénea del festival confunde un cambio de anotación con un cambio de recepción. Por eso el informe separa el PSI de las etiquetas humanas del PSI de las predicciones sobre los 2.542.

El despliegue enseñó a no tratar el modelo analítico y el modelo operativo como el mismo archivo. RoBERTuito pesa cientos de megabytes y no entra en Git; la regresión logística sí, y mantiene el servicio funcionando si faltan los pesos. Volver a entrenar con los comentarios que el propio servicio clasifica fijaría sus errores: esos textos no tienen etiqueta humana.

Dos versiones del corpus convivieron durante el proyecto (2.530 en el notebook y 2.542 en el repositorio). Las métricas del Transformer y el chi-cuadrado salen de la primera; la línea base y la evaluación de aceptación, de la segunda. Dejar esa diferencia por escrito evitó presentarlas como una sola corrida.

Para un proyecto siguiente: definir el neutro con ejemplos frontera antes de anotar, medir el acuerdo entre quienes etiquetan, apartar el conjunto de prueba y no volver a tocarlo, y correr el script de aceptación cada vez que cambien los pesos o entre una edición nueva.

## Impacto del proyecto

IDARTES queda con una lectura reproducible de los comentarios públicos de YouTube de tres ediciones: alrededor de la mitad son positivos, cerca de una cuarta parte negativos, y no hay evidencia de un cambio entre años. Puede usarse como anexo a los indicadores de asistencia y alcance. No reemplaza una encuesta a asistentes ni un análisis de otras redes.

El prototipo clasifica un comentario por consola o por `POST /clasificar`. Corre en la máquina de quien clona el repositorio. No está integrado a los sistemas de IDARTES, no guarda los textos que recibe y no se publicó en un servidor. El costo directo del proyecto es 0 COP; el cómputo de entrenamiento se hizo en Colab y el almacenamiento de los pesos, en Drive.

Queda abierto ampliar la muestra etiquetada, reportar el acuerdo entre anotadores, calibrar las probabilidades y revisar los errores del neutro. El perfil de `referencia.json` permite hacer esa revisión sin perder la comparación contra esta entrega.

## Conclusiones

1. RoBERTuito es el modelo del proyecto. Supera la línea base en más de 25 puntos de F1 macro y cumple el criterio de 0,70 en la prueba apartada de 116 comentarios.
2. La recepción en este corpus de YouTube es estable entre 2023, 2024 y 2025. El p de 0,35 y la V de Cramér de 0,03 van juntos: la diferencia observada es pequeña y compatible con el azar.
3. La clase neutra concentra el error. Cualquier uso operativo debería poder abstenerse cuando la probabilidad no separa neutro de las otras dos clases.
4. La evaluación de los pesos guardados (F1 macro 0,7201 en los 586) vigila el artefacto. La cifra de generalización sigue siendo 0,7588 en los 116 comentarios no vistos.
5. El resultado es descriptivo. Cubre comentarios públicos de YouTube recuperados con un tope de videos y de comentarios por video. No representa a quienes fueron al festival y no identifica la causa de una valoración.

## Presentación del proyecto

La sustentación en video está en
[`videos/presentacion_rock_al_parque.mp4`](../../videos/presentacion_rock_al_parque.mp4):
ocho diapositivas en 3:05, con la narración de William Mora y Jorge Esau Tierradentro.
El video cubre el problema, los datos, el modelo, los errores por clase, la comparación
entre ediciones y los entregables.

## Agradecimientos

El trabajo lo hicieron William Mora y Jorge Esau Tierradentro, en el curso Metodologías Ágiles para el Desarrollo de Proyectos de Machine Learning (2026-2) de la Universidad Nacional de Colombia.

El corpus de entrenamiento es TASS 2020. El modelo de lenguaje es RoBERTuito (Pérez et al., 2022). Los comentarios son públicos y se recuperaron con la YouTube Data API. No hubo financiación externa: el tiempo del equipo, Colab y Drive cubrieron el proyecto. IDARTES es el beneficiario potencial del análisis, no un patrocinador de esta entrega.
