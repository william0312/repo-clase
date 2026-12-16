"""API HTTP mínima para clasificar comentarios.

No depende de FastAPI ni de Flask: usa la biblioteca estándar para que el
prototipo arranque con las mismas dependencias del modelado lineal.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TEXTO = 4_000
MAX_LOTE = 50
MAX_CUERPO = 256_000


def crear_servidor(clasificador, host: str, port: int) -> ThreadingHTTPServer:
    """Devuelve un servidor listo para ``serve_forever``."""

    class Manejador(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            ruta = self.path.split("?", 1)[0]
            if ruta == "/salud":
                self._json(200, {"estado": "ok"})
                return
            if ruta == "/modelo":
                self._json(200, clasificador.metadata)
                return
            self._json(404, {"error": "Ruta no encontrada."})

        def do_POST(self):  # noqa: N802
            ruta = self.path.split("?", 1)[0]
            try:
                cuerpo = self._leer_json()
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return

            if ruta == "/clasificar":
                texto = cuerpo.get("texto") if isinstance(cuerpo, dict) else None
                error = _validar_texto(texto)
                if error:
                    self._json(400, {"error": error})
                    return
                self._json(200, clasificador.clasificar(texto))
                return

            if ruta == "/clasificar-lote":
                textos = cuerpo.get("textos") if isinstance(cuerpo, dict) else None
                error = _validar_lote(textos)
                if error:
                    self._json(400, {"error": error})
                    return
                self._json(200, {"resultados": clasificador.clasificar_lote(textos)})
                return

            self._json(404, {"error": "Ruta no encontrada."})

        def log_message(self, fmt: str, *args) -> None:
            return

        def _leer_json(self):
            longitud = int(self.headers.get("Content-Length", "0"))
            if longitud <= 0:
                raise ValueError("El cuerpo de la petición está vacío.")
            if longitud > MAX_CUERPO:
                raise ValueError("El cuerpo supera el tamaño permitido.")
            crudo = self.rfile.read(longitud)
            try:
                return json.loads(crudo.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("El cuerpo tiene que ser JSON en UTF-8.") from exc

        def _json(self, codigo: int, payload: dict) -> None:
            cuerpo = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

    return ThreadingHTTPServer((host, port), Manejador)


def _validar_texto(texto) -> str | None:
    if not isinstance(texto, str) or not texto.strip():
        return "Falta el campo 'texto' con un comentario no vacío."
    if len(texto) > MAX_TEXTO:
        return f"El comentario supera los {MAX_TEXTO} caracteres."
    return None


def _validar_lote(textos) -> str | None:
    if not isinstance(textos, list) or not textos:
        return "Falta el campo 'textos' con una lista de comentarios."
    if len(textos) > MAX_LOTE:
        return f"El lote supera los {MAX_LOTE} comentarios."
    for texto in textos:
        error = _validar_texto(texto)
        if error:
            return error
    return None
