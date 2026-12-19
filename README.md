# Recepción digital de Rock al Parque (2023–2025)

Proyecto de ciencia de datos para comparar la recepción digital de las ediciones 2023, 2024 y 2025 del festival Rock al Parque, a partir del análisis de sentimiento sobre comentarios públicos de YouTube.

**Beneficiario potencial:** IDARTES (Instituto Distrital de las Artes).
**Dominio:** sector público / gestión cultural.

## Problema

La evaluación del festival se apoya en indicadores cuantitativos (asistencia, alcance, visualizaciones), que no muestran de forma estructurada cómo varía la recepción expresada por las audiencias en canales digitales. El proyecto clasifica los comentarios en Positivo (P), Neutro (NEU) y Negativo (N), y compara estadísticamente la distribución del sentimiento entre ediciones.

## Enfoque

- **Datos:** comentarios públicos de YouTube (2023, 2024, 2025) recuperados con criterios homogéneos; muestra etiquetada manualmente de 586 comentarios; corpus TASS 2020 para entrenamiento.
- **Modelos:** TF-IDF + SVM lineal (línea base), RoBERTa-base-BNE y RoBERTuito con *fine-tuning*.
- **Análisis:** chi-cuadrado de independencia, V de Cramér y comparaciones por pares con corrección de Holm.
- **Metodología:** TDSP, con un flujo de trabajo alineado con CRISP-DM.

## Estructura del repositorio

```
docs/
  business_understanding/   Project charter y definición del problema
  data/                     Definición, diccionario y resumen de datos
  modeling/                 Modelos base y reporte del modelo final
  deployment/               Documentación del despliegue
  acceptance/               Informe de salida
data/                       Datos locales (no versionados; se reconstruyen)
models/                     Modelo de respaldo en Git; los pesos de RoBERTuito se descargan
reports/                    Métricas de modelado y aceptación
Dockerfile                  Imagen del prototipo de servicio
scripts/                    Scripts ejecutables por etapa
src/                        Código fuente del proyecto (paquete Python)
```

## Estado

| Fase TDSP | Estado |
|---|---|
| Entendimiento del negocio | Completo — semana 1 |
| Entendimiento y preparación de datos | Completo — semana 2 |
| Modelado y extracción de características | Completo — fase 3 |
| Despliegue | Prototipo local — fase 4 |
| Aceptación | Completo — `docs/acceptance/exit_report.md` |

## Video de presentación

La presentación del proyecto (8 diapositivas, 3:05, con narración) está en
[`videos/presentacion_rock_al_parque.mp4`](videos/presentacion_rock_al_parque.mp4).

## Equipo

- William Mora
- Jorge Esau Tierradentro

Curso: Metodologías Ágiles para el Desarrollo de Proyectos de Machine Learning (2026-2) — Universidad Nacional de Colombia.

## Datos

El proyecto usa cuatro insumos de datos, todos versionados de forma congelada en Google Drive:

| Insumo | Archivo | Uso |
|---|---|---|
| Corpus completo de Rock al Parque | `dataframe_df.xlsx` | Universo de comentarios (2.706) |
| Muestra etiquetada manualmente | `Con_etiqueta.xlsx` | Evaluación en el dominio (586) |
| Comentarios sin etiqueta | `Sin_etiqueta.xlsx` | Clasificación con el modelo final (1.962) |
| TASS 2020 | `Task1-train-dev.zip` | Entrenamiento y comparación de modelos |

Se descargan y verifican con:

```bash
pip install -e .
python scripts/data_acquisition/main.py --data-dir data/raw --resumen
python scripts/preprocessing/main.py
python scripts/eda/main.py
python scripts/features/main.py --data-dir data/raw
python scripts/training/main.py --data-dir data/raw
python scripts/deployment/descargar_modelo.py
python scripts/deployment/clasificar.py "excelente noche increíble me encantó el concierto"
python scripts/deployment/servir.py
python scripts/acceptance/evaluar.py
```

`evaluar.py` mide los dos modelos ya guardados y escribe `reports/acceptance/evaluacion.md`. El comando con `--referencia` es para un modelo posterior; está en `docs/acceptance/exit_report.md`.

`descargar_modelo.py` baja RoBERTuito desde Drive y lo deja en `models/robertuito_entrenado/`. Sin ese paso, `servir.py` usa la regresión logística que sí está en el repositorio. El detalle está en `docs/deployment/deploymentdoc.md`.

Los archivos no se versionan en Git (`data/` está en `.gitignore`): se reconstruyen con ese script y cada descarga se valida contra un SHA-256 registrado. Así el repositorio no duplica datos de terceros ni comentarios de usuarios, y cualquier persona obtiene exactamente las mismas versiones.

## Reproducibilidad

Los datos se gestionan en versiones congeladas y se verifican con checksum SHA-256; los comandos para reconstruirlos y ejecutar cada fase están en la sección [Datos](#datos). Los pesos de RoBERTuito se descargan de Drive con su huella SHA-256 y la regresión logística de respaldo va en Git. No se incluyen datos personales ni credenciales; la clave de la YouTube Data API no se versiona.
