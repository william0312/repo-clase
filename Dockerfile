FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY models ./models

# torch de CPU: el servicio no usa GPU y la rueda con CUDA pesa ~3 GB de más
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir .

EXPOSE 8000

CMD ["python", "scripts/deployment/servir.py", "--host", "0.0.0.0", "--port", "8000"]
