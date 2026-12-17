"""Carga de un RoBERTuito ya ajustado, guardado como carpeta de Hugging Face.

El servicio lo usa igual que la regresión logística: un comentario entra y
sale la polaridad con su probabilidad. La inferencia corre en el procesador
o en la GPU de Apple, si PyTorch la ve.
"""

from __future__ import annotations

import json
from pathlib import Path

from rockalparque.modelado.caracteristicas import normalizar_robertuito

MAX_LEN = 128
NOMBRE = "robertuito"


def cargar_robertuito(ruta: Path):
    """Carga la carpeta con ``config.json``, los pesos y el tokenizador."""
    ruta = Path(ruta)
    config_path = ruta / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"No hay config.json en {ruta}.")
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            PreTrainedTokenizerFast,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Para servir RoBERTuito instala torch y transformers:\n"
            '  pip install -e ".[nlp]"'
        ) from exc

    config = json.loads(config_path.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in config.get("id2label", {}).items()}
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(ruta / "tokenizer.json"))
    tokenizer.model_max_length = MAX_LEN
    for nombre, pieza in (
        ("pad_token", "<pad>"),
        ("unk_token", "<unk>"),
        ("bos_token", "<s>"),
        ("eos_token", "</s>"),
        ("cls_token", "<s>"),
        ("sep_token", "</s>"),
    ):
        if getattr(tokenizer, nombre) is None:
            setattr(tokenizer, nombre, pieza)

    # La GPU de Apple (mps) repite la misma probabilidad en frases de cierto
    # largo. El procesador coincide con el resultado correcto.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    modelo = AutoModelForSequenceClassification.from_pretrained(
        ruta, local_files_only=True
    )
    modelo.to(device)
    modelo.eval()

    metadata = {
        "nombre": NOMBRE,
        "descripcion": (
            "RoBERTuito ajustado para polaridad en tres clases. "
            "Los pesos vienen de una carpeta exportada; la inferencia "
            "no vuelve a entrenar."
        ),
        "clases": [id2label[i] for i in range(len(id2label))],
        "max_len": MAX_LEN,
        "dispositivo": str(device),
        "ruta": str(ruta),
    }
    return ClasificadorRobertuito(modelo, tokenizer, device, metadata, torch)


class ClasificadorRobertuito:
    """Red cargada en memoria, con la misma interfaz que el pipeline lineal."""

    def __init__(self, modelo, tokenizer, device, metadata: dict, torch):
        self.modelo = modelo
        self.tokenizer = tokenizer
        self.device = device
        self.metadata = metadata
        self._torch = torch

    def clasificar(self, texto: str) -> dict:
        """Devuelve la polaridad y la probabilidad de cada clase."""
        return self.clasificar_lote([texto])[0]

    def clasificar_lote(self, textos: list[str]) -> list[dict]:
        """Clasifica varios comentarios en una sola pasada por la red."""
        if not textos:
            return []
        limpios = [normalizar_robertuito(t) for t in textos]
        lote = self.tokenizer(
            limpios,
            truncation=True,
            padding=True,
            max_length=self.metadata.get("max_len", MAX_LEN),
            return_tensors="pt",
        )
        lote = {k: v.to(self.device) for k, v in lote.items()}
        with self._torch.no_grad():
            logits = self.modelo(**lote).logits
            probs = self._torch.softmax(logits, dim=-1).detach().cpu()

        clases = self.metadata["clases"]
        nombre = self.metadata.get("nombre", NOMBRE)
        salida = []
        for texto, fila in zip(textos, probs):
            indice = int(fila.argmax())
            salida.append(
                {
                    "texto": texto,
                    "polaridad": clases[indice],
                    "probabilidades": {
                        clase: round(float(fila[i]), 4)
                        for i, clase in enumerate(clases)
                    },
                    "modelo": nombre,
                }
            )
        return salida
