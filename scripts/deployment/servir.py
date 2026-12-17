#!/usr/bin/env python3
"""Arranca el prototipo de clasificación en local.

Uso, desde la raíz del repositorio:

    python scripts/deployment/servir.py
    python scripts/deployment/servir.py --host 127.0.0.1 --port 8000

Por defecto escucha solo en localhost. Para un contenedor use ``--host 0.0.0.0``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.despliegue.modelo import cargar, resolver_modelo  # noqa: E402
from rockalparque.despliegue.servicio import crear_servidor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Sirve el clasificador de sentimiento.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument(
        "--modelo",
        type=Path,
        default=None,
        help="Ruta explícita. Si se omite, usa RoBERTuito si existe y, si no, el .joblib.",
    )
    args = parser.parse_args()

    if args.modelo is not None:
        ruta = args.modelo
    elif os.environ.get("MODELO_PATH"):
        ruta = Path(os.environ["MODELO_PATH"])
    else:
        ruta = resolver_modelo()

    clasificador = cargar(ruta)
    servidor = crear_servidor(clasificador, args.host, args.port)
    print(
        f"Clasificador {clasificador.metadata.get('nombre')} en "
        f"http://{args.host}:{args.port}  (modelo: {ruta})",
        flush=True,
    )
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
