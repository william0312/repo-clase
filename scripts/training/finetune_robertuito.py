#!/usr/bin/env python3
"""Ajuste fino de RoBERTuito para el análisis de sentimiento (fase de modelado).

Implementa las dos etapas descritas en ``docs/modeling/model_report.md``:

1. Ajuste con TASS 2020 (train/validación).
2. Ajuste al dominio con la muestra etiquetada de Rock al Parque.

Uso:
    pip install -e ".[nlp]"
    python scripts/training/finetune_robertuito.py --data-dir data/raw
    python scripts/training/finetune_robertuito.py --data-dir data/raw --etapas tass

Requiere GPU para tiempos razonables; funciona en CPU pero es lento.

Estado: script no ejecutado en la entrega de la fase 3. Las métricas del reporte
provienen de la corrida del notebook del proyecto; al ejecutarlo se pueden
reemplazar por una corrida reproducible desde el repositorio.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402

from rockalparque.modelado.datos import cargar_dominio, cargar_tass  # noqa: E402
from rockalparque.modelado.metricas import (  # noqa: E402
    ETIQUETAS,
    metricas_clasificacion,
)
from rockalparque.modelado.caracteristicas import normalizar_robertuito  # noqa: E402

MODELO_POR_DEFECTO = "pysentimiento/robertuito-base-uncased"
LABEL2ID = {et: i for i, et in enumerate(ETIQUETAS)}


def cargar_dependencias():
    """Importa torch/transformers con un mensaje claro si faltan."""
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        sys.exit(
            f"Falta una dependencia ({exc.name}). Instala con:\n"
            '  pip install -e ".[nlp]"'
        )
    return torch, DataLoader, Dataset, AutoModelForSequenceClassification, AutoTokenizer


def construir_dataset(df, tokenizer, torch, Dataset, max_len=128):
    """Devuelve un Dataset de PyTorch con texto normalizado y etiqueta numérica."""

    class DatasetSentimiento(Dataset):
        def __init__(self, frame):
            self.textos = [normalizar_robertuito(t) for t in frame["texto"].tolist()]
            self.etiquetas = [LABEL2ID[t] for t in frame["polaridad"].tolist()]

        def __len__(self):
            return len(self.textos)

        def __getitem__(self, idx):
            codificacion = tokenizer(
                self.textos[idx],
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            return {
                "input_ids": codificacion["input_ids"].squeeze(0),
                "attention_mask": codificacion["attention_mask"].squeeze(0),
                "labels": torch.tensor(self.etiquetas[idx], dtype=torch.long),
            }

    return DatasetSentimiento(df)


def predecir(modelo, cargador, torch, device):
    """Devuelve las predicciones y las etiquetas reales en orden."""
    modelo.eval()
    predicciones, reales = [], []
    with torch.no_grad():
        for lote in cargador:
            salida = modelo(
                input_ids=lote["input_ids"].to(device),
                attention_mask=lote["attention_mask"].to(device),
            )
            predicciones.extend(salida.logits.argmax(dim=-1).cpu().tolist())
            reales.extend(lote["labels"].tolist())
    return reales, predicciones


def ajustar(modelo, cargador, torch, device, epochs=3, lr=1e-5, weight_decay=0.01):
    """Bucle de ajuste fino con AdamW."""
    from torch.optim import AdamW

    optimizador = AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    modelo.train()
    for epoca in range(epochs):
        perdida_total = 0.0
        for lote in cargador:
            optimizador.zero_grad()
            salida = modelo(
                input_ids=lote["input_ids"].to(device),
                attention_mask=lote["attention_mask"].to(device),
                labels=lote["labels"].to(device),
            )
            salida.loss.backward()
            optimizador.step()
            perdida_total += salida.loss.item()
        print(f"    época {epoca + 1}/{epochs} · pérdida media {perdida_total / len(cargador):.4f}")


def evaluar(modelo, cargador, torch, device, nombre: str) -> dict:
    """Calcula métricas y las imprime en formato legible."""
    reales, predichos = predecir(modelo, cargador, torch, device)
    y_true = [ETIQUETAS[i] for i in reales]
    y_pred = [ETIQUETAS[i] for i in predichos]
    metricas = metricas_clasificacion(y_true, y_pred)

    print(f"\n  {nombre}: exactitud {metricas['accuracy']:.4f} · "
          f"F1 macro {metricas['f1_macro']:.4f}")
    for et in ETIQUETAS:
        print(f"    {et}: F1 {metricas['f1_por_clase'][et]:.4f} "
              f"(soporte {metricas['soporte'][et]})")
    return metricas


def main() -> None:
    parser = argparse.ArgumentParser(description="Ajuste fino de RoBERTuito.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--modelo", default=MODELO_POR_DEFECTO)
    parser.add_argument("--salida", type=Path, default=Path("reports/metrics"))
    parser.add_argument("--etapas", nargs="+", choices=["tass", "dominio"],
                        default=["tass", "dominio"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch, DataLoader, Dataset, AutoModel, AutoTokenizer = cargar_dependencias()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    modelo = AutoModel.from_pretrained(
        args.modelo,
        num_labels=len(ETIQUETAS),
        label2id=LABEL2ID,
        id2label={i: et for et, i in LABEL2ID.items()},
    ).to(device)

    resultados: dict[str, dict] = {}

    if "tass" in args.etapas:
        print("\n=== Etapa 1: ajuste con TASS 2020 ===")
        tass = cargar_tass(args.data_dir)
        train = tass[tass["split"] == "train"].reset_index(drop=True)
        valid = tass[tass["split"] == "dev"].reset_index(drop=True)

        loader_train = DataLoader(
            construir_dataset(train, tokenizer, torch, Dataset, args.max_len),
            batch_size=args.batch_size, shuffle=True,
        )
        loader_valid = DataLoader(
            construir_dataset(valid, tokenizer, torch, Dataset, args.max_len),
            batch_size=args.batch_size,
        )
        ajustar(modelo, loader_train, torch, device, args.epochs, args.lr)
        resultados["tass"] = evaluar(modelo, loader_valid, torch, device, "TASS dev")

    if "dominio" in args.etapas:
        print("\n=== Etapa 2: ajuste al dominio Rock al Parque ===")
        dominio = cargar_dominio(args.data_dir)
        # Partición 80/20 estratificada, semilla fija
        from sklearn.model_selection import train_test_split

        train, test = train_test_split(
            dominio, test_size=0.2, stratify=dominio["polaridad"],
            random_state=args.seed,
        )
        loader_train = DataLoader(
            construir_dataset(train, tokenizer, torch, Dataset, args.max_len),
            batch_size=args.batch_size, shuffle=True,
        )
        loader_test = DataLoader(
            construir_dataset(test, tokenizer, torch, Dataset, args.max_len),
            batch_size=args.batch_size,
        )
        ajustar(modelo, loader_train, torch, device, args.epochs, args.lr)
        resultados["dominio"] = evaluar(modelo, loader_test, torch, device, "Dominio test")

    args.salida.mkdir(parents=True, exist_ok=True)
    destino = args.salida / "robertuito.json"
    destino.write_text(
        json.dumps({"modelo": args.modelo, "resultados": resultados},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResultados guardados en: {destino.resolve()}")


if __name__ == "__main__":
    main()
