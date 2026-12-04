"""Pruebas de la limpieza, sin depender de los Excel."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rockalparque.preprocesar import mascara_repeticiones, resolver_duplicados_tass
from rockalparque.texto import normalizar_texto, quitar_urls, texto_para_tfidf


class TextoTest(unittest.TestCase):
    def test_normaliza_entidades_y_espacios(self):
        self.assertEqual(normalizar_texto("  Hola&nbsp;  mundo \n "), "Hola mundo")

    def test_quita_la_url_y_conserva_el_hashtag(self):
        self.assertEqual(quitar_urls("mira https://youtu.be/abc #rock"), "mira #rock")

    def test_tfidf_pasa_a_minusculas_sin_mencion(self):
        self.assertEqual(texto_para_tfidf("Hola @persona #Rock!!"), "hola rock")


class RepeticionTest(unittest.TestCase):
    def test_descarta_la_copia_de_los_cinco_minutos_y_conserva_la_tardia(self):
        df = pd.DataFrame(
            {
                "Video_ID": ["v", "v", "v"],
                "Autor": ["a", "a", "a"],
                "texto_normalizado": ["hola", "hola", "hola"],
                "Fecha_Comentario": pd.to_datetime(
                    ["2024-01-01 10:00:00", "2024-01-01 10:03:00", "2024-01-20 10:00:00"]
                ),
                "Comentario_ID": ["1", "2", "3"],
            }
        )
        cercana, tardia = mascara_repeticiones(df)
        self.assertEqual(cercana.tolist(), [False, True, False])
        self.assertEqual(tardia.tolist(), [False, False, True])


class TassTest(unittest.TestCase):
    def test_saca_la_copia_de_dev_y_conserva_dos_textos_con_el_mismo_id(self):
        df = pd.DataFrame(
            {
                "id": ["1", "1", "2", "2"],
                "split": ["dev", "train", "train", "train"],
                "texto_normalizado": ["hola", "hola", "uno", "dos"],
                "polaridad": ["NEU", "P", "P", "N"],
            }
        )
        conservar, conflictos = resolver_duplicados_tass(df)
        self.assertEqual(conservar.tolist(), [False, True, True, True])
        self.assertEqual(len(conflictos), 1)
        self.assertEqual(conflictos.iloc[0]["polaridad_conservada"], "P")
        self.assertEqual(conflictos.iloc[0]["polaridad_descartada"], "NEU")


if __name__ == "__main__":
    unittest.main()
