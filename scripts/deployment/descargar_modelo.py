#!/usr/bin/env python3
"""Descarga los pesos de RoBERTuito desde Google Drive y verifica el SHA-256.

El zip no entra en Git: pesa unos 385 MB. En el repositorio solo quedan el
identificador de Drive y la huella. El archivo se descomprime en
``models/robertuito_entrenado/``.

Uso, desde la raíz del repositorio:

    python scripts/deployment/descargar_modelo.py
    python scripts/deployment/servir.py --modelo models/robertuito_entrenado
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

# Id del zip en Drive (el tramo de la URL entre /d/ y /view).
DRIVE_ID = "1DJTqSvK0FzTFJQt4_RhrCTuXj2P99iYi"
ARCHIVO = "robertuito_entrenado.zip"
SHA256 = "2e11666a75f70c32dedc9b5502b18259d6358219a975d146008de9532ce7bac9"
CARPETA = "robertuito_entrenado"


def sha256_archivo(ruta: Path) -> str:
    """Devuelve el SHA-256 de un archivo, leído por bloques."""
    huella = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            huella.update(bloque)
    return huella.hexdigest()


def descargar(file_id: str, destino: Path) -> None:
    """Descarga el zip desde Google Drive."""
    try:
        import gdown
    except ImportError:
        sys.exit("Falta gdown. Instala el proyecto con: pip install -e .")

    destino.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(
        f"https://drive.google.com/uc?id={file_id}",
        str(destino),
        quiet=False,
    )
    if not destino.exists() or destino.stat().st_size == 0:
        sys.exit(f"No se pudo descargar {destino.name}. Revisa el enlace de Drive.")


def descomprimir(archivo: Path, destino: Path) -> None:
    """Deja la carpeta del modelo en ``destino``."""
    if destino.exists() and any(destino.iterdir()):
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archivo) as z:
        z.extractall(destino.parent)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga y verifica RoBERTuito.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=RAIZ / "models",
        help="Carpeta donde queda el zip y el modelo descomprimido.",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Vuelve a descargar aunque el zip ya exista.",
    )
    args = parser.parse_args()

    if not DRIVE_ID:
        sys.exit(
            "Falta el id de Google Drive en DRIVE_ID, dentro de este script. "
            "Sube el zip, compártelo con cualquiera que tenga el enlace y "
            f"pega el id. La huella esperada es {SHA256}."
        )

    zip_path = args.models_dir / ARCHIVO
    carpeta = args.models_dir / CARPETA
    if args.forzar or not zip_path.exists():
        print(f"[descarga] {ARCHIVO}")
        descargar(DRIVE_ID, zip_path)
    else:
        print(f"[ok] {zip_path.name} ya está en disco")

    obtenido = sha256_archivo(zip_path)
    if obtenido != SHA256:
        sys.exit(
            f"SHA-256 no coincide.\n  esperado: {SHA256}\n  obtenido:  {obtenido}\n"
            "Borra el zip y vuelve a descargarlo."
        )
    print(f"  sha256 OK: {obtenido}")
    descomprimir(zip_path, carpeta)
    print(f"Modelo listo en: {carpeta.resolve()}")


if __name__ == "__main__":
    main()
