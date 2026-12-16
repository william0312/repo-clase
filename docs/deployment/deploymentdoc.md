# Despliegue de modelos

El producto de esta fase es un **prototipo local**. El [acta del proyecto](../business_understanding/project_charter.md) deja fuera el despliegue dentro de los sistemas de IDARTES: el servicio corre en la máquina de quien clona el repositorio, o en un contenedor, y clasifica un comentario a la vez.

## Decisión de modelo

El modelo analítico de la fase 3 es RoBERTuito ajustado en dos etapas. Sus pesos no están en el repositorio y el entrenamiento pide GPU, así que no se puede servir de forma reproducible en esta entrega.

El modelo **operativo** de esta fase es la línea base que sí se reconstruye en CPU: TF-IDF de unigramas y bigramas más regresión logística con peso de clase balanceado, entrenada solo con TASS 2020. Es el mismo escenario de transferencia reportado en [baseline_models.md](../modeling/baseline_models.md): en los 586 comentarios etiquetados de Rock al Parque alcanza una exactitud de 0,5205 y un F1 macro de 0,4875. RoBERTuito sigue siendo el modelo de referencia analítica (F1 macro 0,7588); este servicio no lo reemplaza.

## Infraestructura

- **Nombre del modelo:** `tfidf-logreg-tass`
- **Plataforma de despliegue:** proceso Python en local (`127.0.0.1:8000`). La misma imagen puede correr en Docker. No hay nube, base de datos ni integración con IDARTES.
- **Requisitos técnicos:**
  - Python 3.9 o superior
  - Dependencias del proyecto: `pandas`, `numpy`, `scikit-learn` (el servicio HTTP usa solo la biblioteca estándar)
  - CPU. No hace falta GPU ni los paquetes de `.[nlp]`
  - El artefacto pesa unos pocos megabytes y se versiona en `models/`
- **Requisitos de seguridad:**
  - El servidor escucha solo en localhost, salvo que se pase `--host 0.0.0.0` (contenedor).
  - No hay autenticación: es un prototipo de una sola máquina. Si se publicara, haría falta un proxy con TLS y una clave de API delante.
  - No se guardan los comentarios que llegan. La respuesta se calcula y se descarta.
  - Cada texto se corta en 4.000 caracteres y cada lote en 50 comentarios, para que una petición no ocupe el proceso.
  - El artefacto aprende vocabulario de TASS 2020, un corpus público de investigación. No incluye los comentarios de YouTube.
  - No hay secretos ni la clave de la API de YouTube en esta fase.
- **Diagrama de arquitectura:**

![Arquitectura del prototipo](arquitectura.svg)

El comentario entra por la línea de comandos o por `POST /clasificar` y llega al servicio. El servicio carga el artefacto y lo pasa por el pipeline: limpieza, TF-IDF y regresión logística. La respuesta sale de ahí, con la clase (`N`, `NEU` o `P`) y la probabilidad de cada una.

## Código de despliegue

- **Archivo principal:** `scripts/deployment/servir.py`
- **Rutas de acceso a los archivos:**

| Pieza | Ruta |
|---|---|
| Entrenar y guardar el artefacto | `scripts/deployment/exportar.py` |
| Servir la API | `scripts/deployment/servir.py` |
| Clasificar sin levantar el servidor | `scripts/deployment/clasificar.py` |
| Pipeline, carga y guardado | `src/rockalparque/despliegue/modelo.py` |
| API HTTP | `src/rockalparque/despliegue/servicio.py` |
| Pesos del modelo | `models/sentimiento_logreg.joblib` |
| Metadatos legibles | `models/sentimiento_logreg.json` |
| Imagen de contenedor | `Dockerfile` |

- **Variables de entorno:**

| Variable | Valor por defecto | Uso |
|---|---|---|
| `HOST` | `127.0.0.1` | Interfaz donde escucha el servicio |
| `PORT` | `8000` | Puerto |
| `MODELO_PATH` | `models/sentimiento_logreg.joblib` | Artefacto a cargar |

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

Con Docker, después de tener el artefacto:

```bash
docker build -t rockalparque-sentimiento .
docker run --rm -p 8000:8000 rockalparque-sentimiento
```

### Instrucciones de configuración

No hay archivo de configuración aparte del artefacto y de las tres variables de arriba. El servicio asume que se ejecuta desde la raíz del repositorio, porque la ruta por defecto del modelo es relativa.

Para apuntar a otra copia del modelo:

```bash
MODELO_PATH=models/sentimiento_logreg.joblib python scripts/deployment/servir.py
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

La polaridad usa las mismas etiquetas del resto del proyecto: `N` negativo, `NEU` neutro, `P` positivo. La probabilidad más alta es la clase devuelta. Con frases explícitas el modelo se decide (por ejemplo, «genial» queda en `P` y «pésimo y horrible» en `N`). Con un comentario indirecto, como «qué buen festival, vuelvo el otro año», las tres probabilidades quedan cerca y la clase puede salir `NEU`: el F1 macro de 0,4875 ya avisaba de ese límite, y es la razón por la que RoBERTuito sigue siendo el modelo analítico.

### Instrucciones de mantenimiento

1. **Regenerar el artefacto** cuando cambie el corpus TASS o la limpieza de `limpiar_texto_svm`. Correr `scripts/deployment/exportar.py` y revisar que el F1 macro en dominio siga en el orden de 0,49. Si baja, el pipeline dejó de coincidir con la fase 3.
2. **No reentrenar con los comentarios que clasifica el servicio.** Esos textos no tienen etiqueta humana. Meterlos al entrenamiento fijaría los errores del propio modelo.
3. **Sustituir el estimador** el día que existan pesos de RoBERTuito: se conserva el mismo contrato (`/clasificar` devuelve `polaridad` y `probabilidades`) y se cambia la carga en `modelo.py`. Hasta entonces el metadato `nombre` tiene que seguir diciendo `tfidf-logreg-tass`, para no presentar la línea base como si fuera el Transformer.
4. **Parar el proceso** con Ctrl+C. No deja datos de comentarios en disco.
5. **Probar el contrato** sin el corpus grande:

```bash
python -m unittest tests/test_despliegue.py
```
