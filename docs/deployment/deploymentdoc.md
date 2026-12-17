# Despliegue de modelos

El producto de esta fase es un **prototipo local**. El [acta del proyecto](../business_understanding/project_charter.md) deja fuera el despliegue dentro de los sistemas de IDARTES: el servicio corre en la máquina de quien clona el repositorio, o en un contenedor, y clasifica un comentario a la vez.

## Decisión de modelo

El servicio elige el modelo al arrancar, sin cambiar el contrato de la API.

1. Si existe `models/robertuito_entrenado/config.json`, carga **RoBERTuito**. Es el modelo de la fase 3 (F1 macro 0,7588 en el dominio). Los pesos no están en Git: se descargan de Drive. La inferencia corre en CPU. Una GPU NVIDIA se usa si el proceso la ve. La GPU de Apple no se usa: en frases cortas devolvía siempre la misma probabilidad.
2. Si esa carpeta no está, carga **TF-IDF + regresión logística** (`models/sentimiento_logreg.joblib`). Ese archivo sí está en el repositorio. En los 586 comentarios etiquetados alcanza exactitud 0,5205 y F1 macro 0,4875, el mismo resultado de [baseline_models.md](../modeling/baseline_models.md).

Una ruta pasada con `--modelo` o con `MODELO_PATH` se carga tal cual, sin este respaldo.

## Infraestructura

- **Nombre del modelo:** `robertuito` si la carpeta descargada está en disco; si no, `tfidf-logreg-tass`.
- **Plataforma de despliegue:** un proceso Python en esta máquina, en `127.0.0.1:8000`. El mismo proceso cabe en el `Dockerfile`. La imagen instala las mismas librerías, pero no incluye el zip de 385 MB, así que sin esa carpeta carga la regresión logística. No hay nube, base de datos ni integración con IDARTES.
- **Requisitos técnicos:**
  - Python 3.9 o superior
  - Siempre: `pandas`, `numpy`, `scikit-learn`. El HTTP usa la biblioteca estándar.
  - `torch` y `transformers` entran en la instalación normal (`pip install -e .`). El `Dockerfile` instala `torch` desde el índice de CPU: la imagen no necesita CUDA y así evita unos 3 GB de librerías. RoBERTuito pide además unos 2 GB de RAM y la carpeta de pesos.
  - CPU para clasificar. Entrenar la red pide GPU y se hizo en Colab. Servir un comentario no la necesita.
  - El `.joblib` pesa 450 KB y va en Git. El zip de RoBERTuito pesa 385 MB y va en Drive.
- **Requisitos de seguridad:**
  - El servidor escucha solo en localhost, salvo que se pase `--host 0.0.0.0` (contenedor).
  - No hay autenticación: es un prototipo de una sola máquina. Si se publicara, haría falta un proxy con TLS y una clave de API delante.
  - No se guardan los comentarios que llegan. La respuesta se calcula y se descarta.
  - Cada texto se corta en 4.000 caracteres y cada lote en 50 comentarios, para que una petición no ocupe el proceso.
  - La regresión logística guarda vocabulario de TASS 2020. RoBERTuito guarda los pesos de la red ajustada. Ninguno de los dos archivos incluye los comentarios de YouTube.
  - No hay secretos ni la clave de la API de YouTube en esta fase.
- **Diagrama de arquitectura:**

![Arquitectura del prototipo](arquitectura.svg)

El comentario entra por la línea de comandos o por `POST /clasificar`. El servicio busca `models/robertuito_entrenado/`. Si está, limpia el texto, lo tokeniza y lo pasa por la red. Si no está, usa el `.joblib`: limpieza TF-IDF, la fila de pesos y la regresión logística. La respuesta es la clase (`N`, `NEU` o `P`) y la probabilidad de cada una. `GET /modelo` dice cuál de los dos quedó cargado.

## Código de despliegue

- **Archivo principal:** `scripts/deployment/servir.py`
- **Rutas de acceso a los archivos:**

| Pieza | Ruta |
|---|---|
| Entrenar y guardar la regresión logística | `scripts/deployment/exportar.py` |
| Descargar los pesos de RoBERTuito | `scripts/deployment/descargar_modelo.py` |
| Servir la API | `scripts/deployment/servir.py` |
| Clasificar sin levantar el servidor | `scripts/deployment/clasificar.py` |
| Pipeline, carga y guardado | `src/rockalparque/despliegue/modelo.py` |
| API HTTP | `src/rockalparque/despliegue/servicio.py` |
| Pesos de la regresión logística | `models/sentimiento_logreg.joblib` |
| Metadatos de esa regresión | `models/sentimiento_logreg.json` |
| Pesos de RoBERTuito (no van en Git) | `models/robertuito_entrenado/` |
| Elección entre los dos | `resolver_modelo` en `src/rockalparque/despliegue/modelo.py` |
| Imagen de contenedor | `Dockerfile` |

- **Variables de entorno:**

| Variable | Valor por defecto | Uso |
|---|---|---|
| `HOST` | `127.0.0.1` | Interfaz donde escucha el servicio |
| `PORT` | `8000` | Puerto |
| `MODELO_PATH` | vacío: elige solo | Si se define, carga esa ruta y no aplica el respaldo |

Los flags `--host`, `--port` y `--modelo` pisan esas variables.

### Contrato de la API

| Método | Ruta | Cuerpo | Respuesta |
|---|---|---|---|
| `GET` | `/salud` | — | `{"estado": "ok"}` |
| `GET` | `/modelo` | — | Metadatos del artefacto |
| `POST` | `/clasificar` | `{"texto": "..."}` | Polaridad y probabilidades |
| `POST` | `/clasificar-lote` | `{"textos": ["...", "..."]}` | Lista de resultados |

Un comentario vacío, un JSON inválido o un lote de más de 50 textos responde `400`.

## Documentación del despliegue

### Instrucciones de instalación

Desde la raíz del repositorio, con el entorno del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

El artefacto ya está en `models/`. Para regenerarlo hace falta el corpus local (no versionado):

```bash
python scripts/data_acquisition/main.py --data-dir data/raw
python scripts/deployment/exportar.py --data-dir data/raw
```

`exportar.py` entrena con TASS y mide otra vez la transferencia al dominio. Esas etiquetas de Rock al Parque no entran al ajuste.

### Pesos de RoBERTuito

La red no entra en Git: el zip pesa 385 MB. Vive en Google Drive, con la misma idea que los Excel del corpus. En el repositorio quedan el identificador del archivo y esta huella SHA-256:

```text
2e11666a75f70c32dedc9b5502b18259d6358219a975d146008de9532ce7bac9
```

Esa huella es la de `robertuito_entrenado.zip`. Quien clona el repo lo obtiene así:

```bash
pip install -e .
python scripts/deployment/descargar_modelo.py
python scripts/deployment/servir.py
```

El script descarga el zip, comprueba el SHA-256 y lo descomprime en `models/robertuito_entrenado/`. Esa carpeta está en `.gitignore`. Al arrancar sin `--modelo`, el servicio ve esa carpeta y carga la red en el procesador. Si la carpeta no está, o si no se llegó a descargar, el mismo comando carga `models/sentimiento_logreg.joblib`.

Con Docker, si no se monta la carpeta de RoBERTuito, se sirve la regresión logística:

```bash
docker build -t rockalparque-sentimiento .
docker run --rm -p 8000:8000 rockalparque-sentimiento
```

### Instrucciones de configuración

No hay archivo de configuración aparte del artefacto y de las tres variables de arriba. El servicio asume que se ejecuta desde la raíz del repositorio, porque la ruta por defecto del modelo es relativa.

Para forzar la regresión logística aunque RoBERTuito esté descargado:

```bash
python scripts/deployment/servir.py --modelo models/sentimiento_logreg.joblib
```

### Instrucciones de uso

Clasificar un comentario sin servidor:

```bash
python scripts/deployment/clasificar.py "excelente noche increíble me encantó el concierto"
```

Levantar la API y consultarla:

```bash
python scripts/deployment/servir.py
```

```bash
curl -s http://127.0.0.1:8000/salud
curl -s http://127.0.0.1:8000/clasificar \
  -H 'Content-Type: application/json' \
  -d '{"texto": "odio este evento, pésimo y horrible"}'
```

La polaridad usa las mismas etiquetas del resto del proyecto: `N` negativo, `NEU` neutro, `P` positivo. La probabilidad más alta es la clase devuelta. Con RoBERTuito, «qué buen festival, vuelvo el otro año» sale `P` y «publican el horario de las bandas» sale `NEU`. Con la regresión logística esas frases quedan cerca entre las tres clases: el F1 macro de 0,4875 es el límite de ese respaldo.

### Costos

| Escenario | Costo | Qué incluye |
|---|---|---|
| Esta máquina, el prototipo de la entrega | 0 | El proceso en `127.0.0.1:8000`. RoBERTuito clasifica un comentario en el procesador en una fracción de segundo. |
| Google Drive, el zip de 385 MB | 0 dentro de la cuota de una cuenta de Google | Solo guarda el archivo. No responde peticiones. |
| Un servidor público encendido todo el día | No cabe en un plan gratis de 512 MB de RAM | La red pide alrededor de 2 GB. Esos planes apagan el proceso o no llegan a cargar los pesos. Por eso la entrega no publica la API. |

### Instrucciones de mantenimiento

1. **Regenerar el artefacto** cuando cambie el corpus TASS o la limpieza de `limpiar_texto_svm`. Correr `scripts/deployment/exportar.py` y revisar que el F1 macro en dominio siga en el orden de 0,49. Si baja, el pipeline dejó de coincidir con la fase 3.
2. **No reentrenar con los comentarios que clasifica el servicio.** Esos textos no tienen etiqueta humana. Meterlos al entrenamiento fijaría los errores del propio modelo.
3. **Actualizar RoBERTuito** cuando haya un zip nuevo: se sube a Drive, se reemplaza `DRIVE_ID` y `SHA256` en `scripts/deployment/descargar_modelo.py`, y se vuelve a correr ese script. El contrato de `/clasificar` no cambia. El metadato `nombre` dice `robertuito` cuando el servicio cargó esa carpeta, y `tfidf-logreg-tass` cuando cargó el `.joblib`.
4. **Parar el proceso** con Ctrl+C. No deja datos de comentarios en disco.
5. **Probar el contrato** sin el corpus grande:

```bash
python -m unittest tests/test_despliegue.py
```
