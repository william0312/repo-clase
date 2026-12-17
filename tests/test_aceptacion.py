"""Pruebas del PSI y de la comparación entre corridas, sin cargar modelos."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rockalparque.aceptacion.drift import (  # noqa: E402
    comparar_corridas,
    comparar_rasgos,
    drift_entre_ediciones,
    histograma,
    psi,
    veredicto_f1,
    veredicto_psi,
)
from rockalparque.aceptacion.evaluacion import construir_corrida  # noqa: E402
from rockalparque.aceptacion.informe import informe_markdown  # noqa: E402


def _corpus() -> pd.DataFrame:
    filas = []
    for edicion, n, categoria in (
        (2023, 6, "P"),
        (2023, 2, "N"),
        (2024, 4, "P"),
        (2024, 4, "N"),
        (2025, 2, "P"),
        (2025, 6, "NEU"),
    ):
        for i in range(n):
            filas.append(
                {
                    "Año_Edición": edicion,
                    "fuente_etiqueta": "humana",
                    "categoria": categoria,
                    "Comentario": f"comentario {edicion} {categoria} {i}",
                    "n_caracteres": 30 + i + (0 if edicion == 2023 else 80),
                    "n_palabras": 5,
                    "n_emojis": 0 if edicion == 2023 else 3,
                    "ratio_mayusculas": 0.0,
                    "n_exclamaciones": 0,
                    "n_interrogaciones": 0,
                }
            )
    return pd.DataFrame(filas)


def _pred(df: pd.DataFrame, columna: str):
    return df[columna].tolist(), [{ "N": 0.2, "NEU": 0.1, "P": 0.7 } for _ in range(len(df))]


class DriftTest(unittest.TestCase):
    def test_el_borde_cae_en_el_bin_de_la_derecha(self):
        conteo = histograma([19, 20, 50], [0, 20, 50, 10**9])
        self.assertEqual(conteo["[0,20)"], 1)
        self.assertEqual(conteo["[20,50)"], 1)
        self.assertEqual(conteo[">=50"], 1)

    def test_psi_de_la_misma_distribucion_es_cero(self):
        conteo = {"N": 10, "NEU": 10, "P": 30}
        self.assertAlmostEqual(psi(conteo, conteo, ["N", "NEU", "P"]), 0.0, places=6)
        self.assertEqual(veredicto_psi(0.0), "estable")

    def test_un_desplazamiento_grande_supera_el_umbral_alto(self):
        referencia = {"N": 50, "NEU": 50, "P": 50}
        actual = {"N": 5, "NEU": 5, "P": 140}
        valor = psi(referencia, actual, ["N", "NEU", "P"])
        self.assertGreater(valor, 0.25)
        self.assertEqual(veredicto_psi(valor), "alto")
        self.assertEqual(veredicto_psi(0.12), "moderado")

    def test_la_caida_de_f1_tiene_tres_niveles(self):
        self.assertEqual(veredicto_f1(-0.01), "estable")
        self.assertEqual(veredicto_f1(-0.03), "caida_moderada")
        self.assertEqual(veredicto_f1(-0.08), "caida_alta")
        self.assertEqual(veredicto_f1(0.04), "mejora")


class CorridaTest(unittest.TestCase):
    def test_el_drift_entre_ediciones_detecta_el_cambio_de_rasgos(self):
        df = _corpus()
        pred, proba = _pred(df, "categoria")
        corrida = construir_corrida(
            df,
            {"modelo": {"pred": pred, "proba": proba, "nota": "prueba"}},
        )
        drift = drift_entre_ediciones(corrida)
        self.assertEqual(drift["ediciones"]["2024"]["rasgos"]["veredicto"], "alto")
        self.assertIn("n_emojis", drift["ediciones"]["2024"]["rasgos"]["por_rasgo"])
        self.assertEqual(corrida["modelos"]["modelo"]["metricas"]["n"], len(df))

    def test_una_corrida_nueva_se_compara_contra_el_mismo_nombre(self):
        df = _corpus()
        pred, proba = _pred(df, "categoria")
        referencia = construir_corrida(
            df, {"modelo": {"pred": pred, "proba": proba, "nota": ""}}
        )
        pred_nueva = ["P"] * len(df)
        actual = construir_corrida(
            df, {"modelo": {"pred": pred_nueva, "proba": proba, "nota": ""}}
        )
        comparacion = comparar_corridas(referencia, actual)
        self.assertTrue(comparacion["modelos"]["modelo"]["mismo_nombre"])
        self.assertEqual(comparacion["datos"]["rasgos"]["veredicto"], "estable")
        self.assertGreater(comparacion["modelos"]["modelo"]["predicciones"]["psi"], 0.0)

    def test_un_nombre_nuevo_se_compara_contra_el_de_mayor_f1(self):
        df = _corpus()
        pred, proba = _pred(df, "categoria")
        referencia = construir_corrida(
            df,
            {
                "debil": {"pred": ["N"] * len(df), "proba": proba, "nota": ""},
                "fuerte": {"pred": pred, "proba": proba, "nota": ""},
            },
        )
        actual = construir_corrida(
            df, {"nuevo": {"pred": pred, "proba": proba, "nota": ""}}
        )
        comparacion = comparar_corridas(referencia, actual)
        self.assertEqual(comparacion["modelos"]["nuevo"]["contra"], "fuerte")
        self.assertFalse(comparacion["modelos"]["nuevo"]["mismo_nombre"])

    def test_el_informe_nombra_el_conjunto_etiquetado(self):
        df = _corpus()
        pred, proba = _pred(df, "categoria")
        corrida = construir_corrida(
            df, {"modelo": {"pred": pred, "proba": proba, "nota": "nota de prueba"}}
        )
        corrida["drift_temporal"] = drift_entre_ediciones(corrida)
        texto = informe_markdown(corrida)
        self.assertIn("Con_etiqueta.xlsx", texto)
        self.assertIn("2023=8", texto)
        self.assertNotIn("{'N'", texto)
        self.assertIn("nota de prueba", texto)
        self.assertIn("modelo", texto)

    def test_rechaza_versiones_distintas(self):
        df = _corpus()
        pred, proba = _pred(df, "categoria")
        referencia = construir_corrida(
            df, {"modelo": {"pred": pred, "proba": proba, "nota": ""}}
        )
        actual = dict(referencia)
        actual["version"] = referencia["version"] + 1
        with self.assertRaises(ValueError):
            comparar_corridas(referencia, actual)

    def test_comparar_rasgos_vacio_queda_estable(self):
        self.assertEqual(comparar_rasgos({}, {})["veredicto"], "estable")


if __name__ == "__main__":
    unittest.main()
