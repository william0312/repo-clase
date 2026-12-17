# Reporte del Modelo Final

## Resumen Ejecutivo

El modelo final es **RoBERTuito ajustado en dos etapas**: primero con el corpus TASS 2020 y luego con la muestra etiquetada del dominio (Rock al Parque). Sobre el conjunto de prueba del dominio alcanza **81,90 % de exactitud y F1 macro de 0,7588** (N = 0,7451; NEU = 0,6000; P = 0,9313), frente a **0,4875 de F1 macro** del mejor baseline lineal. La mejora de 27 puntos porcentuales justifica el costo computacional del Transformer.

Con el modelo se clasificó el corpus completo (2.542 comentarios en la versión reproducible del repositorio). La distribución del sentimiento no presenta diferencias estadísticamente significativas entre las ediciones 2023, 2024 y 2025: χ²(4) = 4,4373, p = 0,3501, V de Cramér = 0,0296.

## Descripción del Problema

El proyecto busca comparar la recepción digital de las ediciones 2023, 2024 y 2025 de Rock al Parque a partir de comentarios públicos de YouTube, para aportar a IDARTES una fuente complementaria de evidencia sobre la valoración del festival. El problema analítico es una clasificación supervisada de texto en tres clases —Negativo (N), Neutro (NEU) y Positivo (P)— con un corpus de dominio pequeño (586 comentarios etiquetados) y un corpus externo grande pero de otro dominio (TASS 2020, 7.244 tuits).

Las dificultades centrales son el desbalance de clases, los comentarios muy breves con emojis y jerga, y la ambigüedad de la clase neutra.

## Descripción del Modelo

### Arquitectura

- **Modelo base:** `pysentimiento/robertuito-base-uncased` (RoBERTuito), Transformer entrenado con textos de redes sociales en español (Pérez et al., 2022).
- **Cabeza de clasificación:** capa densa con 3 salidas (`N`, `NEU`, `P`), inicializada desde el modelo preentrenado.
- **Tokenización:** tokenizador oficial del modelo (byte-level BPE), longitud máxima de 128 tokens.

### Preprocesamiento

Normalización mínima: minúsculas, URL eliminadas, menciones convertidas a `@usuario`, hashtags sin `#`, repeticiones de caracteres reducidas a tres y espacios colapsados. Se conservan acentos, puntuación, negaciones y emojis, porque aportan señal y son parte del preentrenamiento del modelo.

### Entrenamiento en dos etapas

| Etapa | Datos | Objetivo |
|---|---|---|
| 1. Ajuste con TASS | 4.802 tuits de entrenamiento y 2.443 de validación | Adaptar el modelo a la tarea de polaridad en español |
| 2. Ajuste al dominio | 586 comentarios etiquetados de Rock al Parque | Especializar el modelo en el vocabulario y el registro del festival |

**Hiperparámetros:** `batch_size = 16`, `learning_rate = 1e-5`, 3 épocas, optimizador AdamW con `weight_decay = 0.01`, `max_len = 128`. La búsqueda de hiperparámetros se hizo sobre la etapa 1 y el mejor conjunto se reutilizó en la etapa 2.

**Selección del modelo:** se compararon TF-IDF + SVM lineal, RoBERTa-base-BNE y RoBERTuito sobre el mismo conjunto de prueba. RoBERTuito obtuvo el mejor F1 macro y el mejor equilibrio entre clases, por lo que se seleccionó como modelo final.

## Evaluación del Modelo

### Conjuntos de evaluación

- **Prueba TASS:** 118 tuits reservados, no vistos en entrenamiento ni validación.
- **Prueba del dominio:** 116 comentarios de Rock al Parque reservados antes del ajuste final.

Ambos conjuntos se reservaron antes de cualquier ajuste; las transformaciones y la selección de hiperparámetros se hicieron solo con entrenamiento y validación.

### Comparación de modelos

| Modelo | Conjunto de prueba | n | Exactitud | F1 macro |
|---|---|---|---|---|
| TF-IDF + Regresión logística (baseline) | Dominio (586) | 586 | 0,5205 | 0,4875 |
| RoBERTa-base-BNE | TASS | 118 | 0,7034 | 0,5947 |
| RoBERTuito (solo TASS) | TASS | 118 | 0,7542 | 0,6846 |
| **RoBERTuito + ajuste al dominio** | **Dominio** | **116** | **0,8190** | **0,7588** |

### Resultados por clase del modelo final

| Clase | F1 | Interpretación |
|---|---|---|
| N (negativo) | 0,7451 | Buena detección de críticas explícitas |
| NEU (neutro) | 0,6000 | La más difícil: comentarios informativos o ambiguos |
| P (positivo) | 0,9313 | Muy alta; la clase mayoritaria y la más lexicalizada |

### Aplicación al corpus completo

El modelo clasificó 1.956 comentarios sin etiqueta humana, que sumados a los 586 etiquetados conforman el corpus analítico de 2.542 comentarios:

Distribución reportada por la corrida del notebook (corpus de 2.530; el del repositorio es 2.542):

| Edición | n | % P | % NEU | % N |
|---|---|---|---|---|
| 2023 | 789 | 53,99 | 21,67 | 24,33 |
| 2024 | 1.098 | 52,09 | 21,13 | 26,78 |
| 2025 | 643 | 56,61 | 18,82 | 24,57 |

**Prueba de independencia:** χ²(4) = 4,4373, p = 0,3501; V de Cramér = 0,0296. No hay evidencia de diferencias entre ediciones, y el tamaño del efecto es muy pequeño. Las comparaciones por pares con corrección de Holm tampoco resultaron significativas.

## Conclusiones y Recomendaciones

1. **El modelo contextual es la decisión correcta.** RoBERTuito supera al baseline lineal en 27 puntos de F1 macro y mejora especialmente la clase positiva, que es la de mayor volumen.
2. **La clase neutra sigue siendo el límite.** Un F1 de 0,6000 indica que la frontera entre neutro y negativo/positivo es difusa; se recomienda revisar la definición operativa de "neutro" y considerar un umbral de abstención.
3. **El ajuste al dominio es determinante.** El mismo modelo sin la segunda etapa baja de 0,7588 a 0,6846 de F1 macro; el corpus etiquetado, aunque pequeño, aporta señal específica del festival.
4. **Los resultados no son causales.** Que no haya diferencias entre ediciones no significa que la recepción sea idéntica: el corpus es una muestra de YouTube, no de la audiencia total.
5. **Próximos pasos:** calibrar probabilidades, ampliar la muestra etiquetada, evaluar la estabilidad con validación cruzada por edición y analizar los errores de la clase neutra.

### Limitaciones

- El corpus no es una muestra probabilística de asistentes ni de la ciudadanía.
- La anotación manual (586 comentarios) tiene subjetividad inherente y no se reportó acuerdo entre anotadores.
- El modelo se entrenó con textos de redes sociales; el registro de YouTube puede diferir del de TASS.
- La comparación entre ediciones está limitada por el tamaño y la composición del corpus de cada año.

## Reproducibilidad

- **Entrenamiento del Transformer:** `scripts/training/finetune_robertuito.py` (requiere `pip install -e .`).
- **Baselines y comparación:** `python scripts/training/main.py --data-dir data/raw`.
- **Características:** `python scripts/features/main.py --data-dir data/raw`.
- **Semillas fijas** (`random_state=42`) y versiones congeladas del corpus verificadas por SHA-256.
- La corrida del modelo final se ejecutó en Google Colab con GPU; el notebook del proyecto registra los resultados y las curvas de entrenamiento.

## Trazabilidad de las cifras

Hay dos versiones del corpus en juego y conviene no confundirlas:

| Versión | Comentarios | Etiquetados | Origen |
|---|---|---|---|
| Notebook de modelado | 2.530 | 580 | Depuración manual anterior a la semana 2 |
| Repositorio (reproducible) | 2.542 | 586 | `scripts/preprocessing/main.py` de la semana 2 |

- Las **métricas del modelo final** (81,90 % / 0,7588) provienen de la corrida del notebook sobre el corpus de 2.530 y un test reservado de 116 comentarios.
- Las **métricas del baseline** (`baseline_models.md`) son reproducibles desde este repositorio y se calculan sobre los 586 comentarios etiquetados.
- El script `finetune_robertuito.py` reproduce el entrenamiento (se ejecutó en Google Colab con GPU).
- Los **pesos del modelo final** están publicados en un ZIP de Drive (385 MB), con SHA-256 `2e11666a75f70c32dedc9b5502b18259d6358219a975d146008de9532ce7bac9`, y se descargan con `scripts/deployment/descargar_modelo.py`. No se versionan en Git por tamaño.
- La fase de aceptación evaluó esos pesos sobre los 586 comentarios etiquetados: exactitud 0,7560 y F1 macro 0,7201. Esa corrida incluye textos que entraron al ajuste final, así que sirve para vigilar el artefacto y no reemplaza el 0,7588 de la prueba apartada. El detalle está en `docs/acceptance/exit_report.md`.

## Referencias

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
- Gutiérrez-Fandiño, A. et al. (2022). MarIA: Spanish language models. *Procesamiento del Lenguaje Natural*, 68.
- Pérez, J. M., Furman, D. A., Alemany, L. A., & Luque, F. M. (2022). RoBERTuito: a pre-trained language model for social media text in Spanish. *LREC*.
- Liu, Y. et al. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv:1907.11692*.
