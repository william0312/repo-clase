#!/usr/bin/env python3
"""Clasifica uno o varios comentarios con el modelo ya exportado.

Uso, desde la raíz del repositorio:

    python scripts/deployment/clasificar.py "Qué buen festival, vuelvo el otro año"
    python scripts/deployment/clasificar.py --archivo comentarios.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from rockalparque.despliegue.modelo import cargar, resolver_modelo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasifica comentarios ya guardados.")
    parser.add_argument("texto", nargs="*", help="Comentarios a clasificar.")
    parser.add_argument(
        "--archivo",
        type=Path,
        help="Un comentario por línea. Las líneas vacías se ignoran.",
    )
    parser.add_argument("--modelo", type=Path, default=None)
    args = parser.parse_args()
    if args.modelo is not None:
        ruta = args.modelo
    elif os.environ.get("MODELO_PATH"):
        ruta = Path(os.environ["MODELO_PATH"])
    else:
        ruta = resolver_modelo()

    textos = list(args.texto)
    if args.archivo:
        lineas = args.archivo.read_text(encoding="utf-8").splitlines()
        textos.extend(linea.strip() for linea in lineas if linea.strip())
    if not textos:
        parser.error("Pasa un comentario o un archivo con --archivo.")

    clasificador = cargar(ruta)
    resultados = clasificador.clasificar_lote(textos)
    if len(resultados) == 1:
        print(json.dumps(resultados[0], ensure_ascii=False, indent=2))
        return
    for item in resultados:
        print(f"{item['polaridad']}\t{item['texto']}")


if __name__ == "__main__":
    main()
