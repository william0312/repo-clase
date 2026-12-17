"""Pruebas del pipeline de despliegue, con un corpus diminuto."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rockalparque.despliegue.modelo import entrenar, guardar, cargar, resolver_modelo  # noqa: E402
from rockalparque.despliegue.servicio import crear_servidor  # noqa: E402


def _corpus() -> pd.DataFrame:
    filas = [
        ("odio el sonido y la fila", "N"),
        ("pésimo audio, no se escuchaba", "N"),
        ("horrible organización del ingreso", "N"),
        ("mal sonido durante todo el show", "N"),
        ("el horario del concierto es a las seis", "NEU"),
        ("la entrada general abre a las dos", "NEU"),
        ("informan que el escenario cambia de hora", "NEU"),
        ("publican el mapa del parque", "NEU"),
        ("qué buen festival, vuelvo el otro año", "P"),
        ("me encantó el cierre, increíble", "P"),
        ("excelente noche y gran ambiente", "P"),
        ("felicidades por el concierto", "P"),
    ]
    return pd.DataFrame(filas, columns=["texto", "polaridad"])


class ModeloTest(unittest.TestCase):
    def test_entrena_clasifica_y_redondea_probabilidades(self):
        clasificador = entrenar(_corpus(), max_features=100, min_df=1)
        resultado = clasificador.clasificar("qué buen festival, vuelvo")
        self.assertEqual(resultado["polaridad"], "P")
        self.assertEqual(set(resultado["probabilidades"]), {"N", "NEU", "P"})
        self.assertAlmostEqual(sum(resultado["probabilidades"].values()), 1.0, places=2)

    def test_rechaza_un_artefacto_inexistente(self):
        with self.assertRaises(FileNotFoundError):
            cargar(Path("/tmp/no-existe-sentimiento.joblib"))

    def test_sin_robertuito_elige_la_regresion(self):
        import tempfile

        with tempfile.TemporaryDirectory() as carpeta:
            base = Path(carpeta)
            logreg = base / "sentimiento_logreg.joblib"
            logreg.write_text("x", encoding="utf-8")
            elegido = resolver_modelo(
                None, robertuito=base / "robertuito_entrenado", logreg=logreg
            )
        self.assertEqual(elegido, logreg)

    def test_con_config_elige_robertuito(self):
        import tempfile

        with tempfile.TemporaryDirectory() as carpeta:
            base = Path(carpeta)
            red = base / "robertuito_entrenado"
            red.mkdir()
            (red / "config.json").write_text("{}", encoding="utf-8")
            logreg = base / "sentimiento_logreg.joblib"
            elegido = resolver_modelo(None, robertuito=red, logreg=logreg)
        self.assertEqual(elegido, red)

    def test_el_joblib_vuelve_a_cargar(self):
        import tempfile

        clasificador = entrenar(_corpus(), max_features=100, min_df=1)
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "modelo.joblib"
            guardar(clasificador, ruta)
            cargado = cargar(ruta)
        self.assertEqual(
            cargado.clasificar("pésimo audio")["polaridad"],
            clasificador.clasificar("pésimo audio")["polaridad"],
        )


class ServicioTest(unittest.TestCase):
    def setUp(self):
        self.clasificador = entrenar(_corpus(), max_features=100, min_df=1)
        self.servidor = crear_servidor(self.clasificador, "127.0.0.1", 0)
        self.hilo = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        self.hilo.start()
        self.base = f"http://127.0.0.1:{self.servidor.server_address[1]}"

    def tearDown(self):
        self.servidor.shutdown()
        self.hilo.join(timeout=3)
        self.servidor.server_close()

    def _post(self, ruta: str, payload: dict):
        datos = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + ruta,
            data=datos,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_salud_y_clasificacion(self):
        with urllib.request.urlopen(self.base + "/salud") as resp:
            self.assertEqual(json.loads(resp.read())["estado"], "ok")
        codigo, cuerpo = self._post(
            "/clasificar", {"texto": "qué buen festival, vuelvo el otro año"}
        )
        self.assertEqual(codigo, 200)
        self.assertEqual(cuerpo["polaridad"], "P")

    def test_rechaza_texto_vacio(self):
        codigo, cuerpo = self._post("/clasificar", {"texto": "   "})
        self.assertEqual(codigo, 400)
        self.assertIn("texto", cuerpo["error"])
