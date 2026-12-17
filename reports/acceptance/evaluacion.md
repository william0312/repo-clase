# Evaluación de aceptación

Corpus analítico de Rock al Parque. Las métricas usan solo los comentarios con etiqueta humana; el drift de rasgos y de predicciones usa el corpus completo.

Corpus completo: 2542 comentarios (2023=781, 2024=1101, 2025=660).

Muestra etiquetada: 586 comentarios de `Con_etiqueta.xlsx` (2023=169, 2024=196, 2025=221). N=139, NEU=120, P=327.

| Edición | n | N | NEU | P |
|---|---:|---:|---:|---:|
| 2023 | 169 | 21 | 40 | 108 |
| 2024 | 196 | 63 | 53 | 80 |
| 2025 | 221 | 55 | 27 | 139 |

## Métricas

Conjunto de evaluación: los comentarios con etiqueta humana. No se reentrena ningún modelo; se cargan los artefactos guardados.

| Modelo | n | Exactitud | F1 macro | F1 N | F1 NEU | F1 P |
|---|---:|---:|---:|---:|---:|---:|
| tfidf-logreg-tass | 586 | 0.5205 | 0.4875 | 0.4384 | 0.3742 | 0.6498 |
| robertuito | 586 | 0.7560 | 0.7201 | 0.7368 | 0.5631 | 0.8604 |

**tfidf-logreg-tass.** Entrenada solo con TASS 2020. Estos comentarios no entraron al ajuste, así que la medición es de transferencia al festival.

Matriz de confusión de tfidf-logreg-tass (filas: real, columnas: predicho).

| Real \ predicho | N | NEU | P |
|---|---:|---:|---:|
| N | 64 | 50 | 25 |
| NEU | 37 | 61 | 22 |
| P | 52 | 95 | 180 |

**Aviso sobre robertuito.** Parte de estos 586 comentarios entró al ajuste de dominio. Esta cifra vigila el artefacto guardado; no reemplaza el F1 macro de 0,7588 medido en los 116 comentarios apartados del notebook.

Matriz de confusión de robertuito (filas: real, columnas: predicho).

| Real \ predicho | N | NEU | P |
|---|---:|---:|---:|
| N | 91 | 45 | 3 |
| NEU | 12 | 87 | 21 |
| P | 5 | 57 | 265 |

## Métricas por edición

El mismo conjunto etiquetado, partido por `Año_Edición`. Sirve para ver si la calidad del modelo se sostiene de un año a otro.

| Modelo | Edición | n | Exactitud | F1 macro |
|---|---:|---:|---:|---:|
| tfidf-logreg-tass | 2023 | 169 | 0.5207 | 0.4746 |
| tfidf-logreg-tass | 2024 | 196 | 0.5255 | 0.5174 |
| tfidf-logreg-tass | 2025 | 221 | 0.5158 | 0.4554 |
| robertuito | 2023 | 169 | 0.7278 | 0.6349 |
| robertuito | 2024 | 196 | 0.7806 | 0.7732 |
| robertuito | 2025 | 221 | 0.7557 | 0.7039 |

## Drift entre ediciones

La edición 2023 es la referencia. Cada cifra de abajo dice qué tanto se aleja una edición posterior de esa referencia.

El PSI compara dos distribuciones. Cero significa que son iguales. Por debajo de 0.10 el cambio se trata como estable, entre 0.10 y 0.25 como moderado, y desde 0.25 como alto.

En el F1 macro, una caída de más de 0.02 respecto a 2023 se marca como moderada y una de más de 0.05 como alta.

### Rasgos del texto

Estos PSI usan todos los comentarios de la edición (largo, palabras, emojis, mayúsculas, exclamaciones e interrogaciones).

| Rasgo | PSI 2024 vs 2023 | PSI 2025 vs 2023 |
|---|---:|---:|
| n_caracteres | 0.0157 (estable) | 0.0432 (estable) |
| n_palabras | 0.0078 (estable) | 0.0531 (estable) |
| n_emojis | 0.0117 (estable) | 0.0249 (estable) |
| ratio_mayusculas | 0.0145 (estable) | 0.0144 (estable) |
| n_exclamaciones | 0.0001 (estable) | 0.0001 (estable) |
| n_interrogaciones | 0.0011 (estable) | 0.0007 (estable) |

### Etiquetas humanas y predicciones

El PSI de etiquetas usa solo la muestra etiquetada. El PSI de predicciones usa todos los comentarios de la edición. El F1 de la fila también es solo de la muestra etiquetada.

| Edición | PSI etiquetas | PSI pred. tfidf-logreg-tass | PSI pred. robertuito | Δ F1 tfidf-logreg-tass | Δ F1 robertuito |
|---|---:|---:|---:|---:|---:|
| 2024 | 0.2954 (alto) | 0.0051 (estable) | 0.0028 (estable) | +0.0428 (mejora) | +0.1383 (mejora) |
| 2025 | 0.1624 (moderado) | 0.0068 (estable) | 0.0031 (estable) | -0.0192 (estable) | +0.0691 (mejora) |

El PSI de las etiquetas humanas mide la mezcla de la muestra anotada, no la de todo YouTube. Si ese PSI sube y el de los rasgos sigue bajo, cambió la composición de lo etiquetado y no la forma de los comentarios.

## Acuerdo entre modelos

tfidf-logreg-tass y robertuito predicen la misma clase en el 58.1 % de los 2542 comentarios del corpus. El desacuerdo es 41.9 %.

## Cómo volver a evaluar

Sin argumentos, el script mide los modelos que ya están en el repositorio: `models/sentimiento_logreg.joblib` y `models/robertuito_entrenado`.

```bash
python scripts/acceptance/evaluar.py
```

Esa corrida deja `reports/acceptance/referencia.json`. Un modelo distinto se compara contra esa foto. La carpeta del modelo nuevo tiene que existir.

```bash
python scripts/acceptance/evaluar.py \
  --referencia reports/acceptance/referencia.json \
  --robertuito models/robertuito_nuevo
```

Sin `--actualizar-referencia`, la foto original no se pisa.
