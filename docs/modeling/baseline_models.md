# Reporte del Modelo Baseline

## Descripción del modelo

La línea base establece el desempeño mínimo que debe superar cualquier modelo del proyecto. Se evaluaron cuatro alternativas sobre la misma representación TF-IDF, de menor a mayor complejidad:

| Modelo | Configuración | Papel |
|---|---|---|
| `dummy` | `DummyClassifier(strategy="most_frequent")` | Piso trivial: predice siempre la clase mayoritaria del entrenamiento |
| `svm` | `LinearSVC(C=1.0, class_weight="balanced")` | Línea base estándar para texto en español |
| `logreg` | `LogisticRegression(C=1.0, class_weight="balanced")` | Línea base probabilística; permite umbral y calibración |
| `nb` | `ComplementNB()` | Línea base generativa, rápida y robusta con clases desbalanceadas |

El peso balanceado de clase compensa que `P` sea mayoritaria en el dominio (327 de 586 comentarios, 55,8 %).

## Variables de entrada

- **Texto normalizado** con `limpiar_texto_svm`: minúsculas, sin URL, menciones ni hashtags, solo letras y espacios, stopwords y palabras de 1–2 letras eliminadas.
- **Representación:** TF-IDF con n-gramas de 1 y 2, `min_df=2`, `sublinear_tf=True` y máximo 50.000 características.
- **Ajuste del vectorizador:** únicamente con el conjunto de entrenamiento; el de prueba se transforma con el vocabulario aprendido (sin fuga de información).
- **Cardinalidad resultante:** 4.979 características en el escenario TASS y 7.387 en el escenario de dominio.

## Variable objetivo

`polaridad` con tres clases: `N` (negativo), `NEU` (neutro) y `P` (positivo). Proviene de las etiquetas de TASS 2020 y de la anotación manual del corpus de Rock al Parque.

## Evaluación del modelo

### Escenarios

| Escenario | Entrenamiento | Prueba | Propósito |
|---|---|---|---|
| TASS | 4.802 tuits (`split=train`) | 2.443 tuits (`split=dev`) | Medir el techo de la representación en su dominio original |
| Dominio | 7.245 tuits (TASS completo) | 586 comentarios de Rock al Parque | Medir la transferencia al dominio objetivo |

### Métricas de evaluación

Exactitud, F1 macro (métrica principal), F1 ponderado, precisión y recall macro, F1 por clase, matriz de confusión y ROC-AUC cuando el modelo expone probabilidades.

### Resultados de evaluación

**Escenario TASS**

| Modelo | Exactitud | F1 macro | F1 ponderado | F1 N | F1 NEU | F1 P |
|---|---|---|---|---|---|---|
| dummy | 0,3893 | 0,1868 | 0,2182 | 0,5604 | 0,0000 | 0,0000 |
| svm | 0,5141 | 0,5077 | 0,5109 | 0,5790 | 0,4003 | 0,5437 |
| **logreg** | **0,5289** | **0,5260** | **0,5279** | 0,5815 | 0,4265 | 0,5701 |
| nb | 0,5239 | 0,5113 | 0,5150 | 0,5970 | 0,3772 | 0,5597 |

**Escenario dominio (Rock al Parque)**

| Modelo | Exactitud | F1 macro | F1 ponderado | F1 N | F1 NEU | F1 P |
|---|---|---|---|---|---|---|
| dummy | 0,2372 | 0,1278 | 0,0910 | 0,3834 | 0,0000 | 0,0000 |
| svm | 0,5102 | 0,4819 | 0,5313 | 0,4444 | 0,3762 | 0,6252 |
| **logreg** | **0,5205** | **0,4875** | **0,5432** | 0,4384 | 0,3742 | 0,6498 |
| nb | 0,5000 | 0,4558 | 0,5198 | 0,4193 | 0,3077 | 0,6404 |

**Matriz de confusión del mejor baseline (logreg, dominio)** — filas: real; columnas: predicho.

|  | N | NEU | P |
|---|---|---|---|
| **N** | 64 | 50 | 25 |
| **NEU** | 37 | 61 | 22 |
| **P** | 52 | 95 | 180 |

**Nota sobre la partición de TASS.** El script de entrenamiento lee los TSV crudos (7.245 filas: 4.802 de `train` y 2.443 de `dev`). El preprocesamiento de la semana 2 retira un duplicado entre `train` y `dev`, por lo que `data_summary.md` reporta 7.244 (4.802 y 2.442). La diferencia es de un registro y no altera las conclusiones.

### Artefactos

Los resultados completos (incluidas precisiones, recalls, soportes y matrices) se generan con:

```bash
python scripts/training/main.py --data-dir data/raw --salida reports/metrics
```

y quedan en `reports/metrics/tass.json` y `reports/metrics/dominio.json`.

## Análisis de los resultados

1. **El baseline trivial confirma el desbalance.** `dummy` predice la clase mayoritaria de TASS (`N`) y obtiene 23,7 % de exactitud en el dominio: cualquier modelo útil debe superar ampliamente ese piso.
2. **La transferencia de dominio funciona, pero con pérdida.** El mejor modelo pasa de F1 macro 0,5260 (TASS) a 0,4875 (dominio), una caída de 3,9 puntos. La representación captura algo del sentimiento general, pero el vocabulario del festival (bandas, escenario, sonido, logística) no está en TASS.
3. **La clase neutra es el cuello de botella.** Su F1 cae a 0,3742 en el dominio: 95 comentarios positivos se predicen como neutros y 50 negativos también. Es consistente con la ambigüedad de los comentarios informativos ("¿alguien sabe qué canción es?", "2:44").
4. **`logreg` es el mejor baseline en ambos escenarios**, con ventaja sobre `svm` y `nb` en F1 macro y en la clase positiva. Su ROC-AUC de 0,709 en el dominio indica una capacidad de ordenamiento moderada, aprovechable si se ajusta el umbral.
5. **El sesgo hacia `P` es alto:** 180 de 327 positivos se aciertan, pero 95 pasan a neutro. El modelo es conservador para declarar neutralidad, coherente con el peso balanceado y con la definición amplia de la clase.

## Conclusiones

- La línea base queda en **F1 macro 0,4875** en el dominio y **0,5260** en TASS; ese es el umbral que debe superar el modelo final.
- La representación TF-IDF con modelos lineales es insuficiente para el objetivo: no distingue matices ni contextualiza negaciones, y depende de palabras vistas.
- El siguiente paso es un modelo contextual en español (RoBERTuito) ajustado al dominio, que se documenta en `model_report.md`.
- Estos resultados son reproducibles con semilla fija y particiones deterministas; las cifras de este reporte provienen de la ejecución del script sobre las versiones congeladas del corpus.

## Referencias

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *EMNLP*.
- Pérez, J. M., Furman, D. A., Alemany, L. A., & Luque, F. M. (2022). RoBERTuito: a pre-trained language model for social media text in Spanish. *LREC*.
