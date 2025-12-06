"""
Treina e avalia um modelo YOLOv11 com o dataset preparado.

Pre-requisitos:
- Executar antes: `python prepare_yolo_data.py --subset 8000` (ou outro tamanho).
- Instalar: `pip install ultralytics matplotlib seaborn pyyaml`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from ultralytics import YOLO


def plot_confusion_matrix(cm: np.ndarray, class_names, save_path: Path) -> None:
    """Gera e salva a matriz de confusao (sem a classe background)."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        fmt=".2f",
        cbar=True,
    )
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.title("Matriz de confusao")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def train_and_eval(
    data_yaml: Path,
    model_ckpt: str,
    epochs: int,
    imgsz: int,
    batch: int,
    conf: float,
    device: str,
    workers: int,
    cache: bool,
) -> None:
    model = YOLO(model_ckpt)

    print("Iniciando treino ...")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/placas",
        name="yolo11",
        pretrained=True,
        workers=workers,
        cache=cache,
    )

    print("Avaliando no conjunto de teste ...")
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=conf,
        project="runs/placas",
        name="yolo11",
        save_json=True,
        plots=True,  # tambem salva confusion_matrix.png na pasta do run
    )

    precision = metrics.box.mp  # media entre classes
    recall = metrics.box.mr
    map50 = metrics.box.map50  # mAP@0.5 (IoU=0.5)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)

    print(f"Precisao (P): {precision:.4f}")
    print(f"Recall (R):   {recall:.4f}")
    print(f"IoU (mAP50):  {map50:.4f}")
    print(f"F1-Score:     {f1:.4f}")

    # Matriz de confusao (remove linha/coluna de background, ultima posicao)
    cm_full = metrics.confusion_matrix.matrix
    class_names = metrics.names or model.names
    cm = cm_full[:-1, :-1]
    plot_confusion_matrix(
        cm,
        class_names=class_names,
        save_path=Path("runs/placas/yolo11/confusion_matrix_custom.png"),
    )
    print("Matriz de confusao salva em runs/placas/yolo11/confusion_matrix_custom.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treinar e avaliar YOLOv11 em placas.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data_yolo") / "data.yaml",
        help="Caminho do data.yaml gerado na preparacao.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Checkpoint inicial (yolo11n.pt, yolo11s.pt, etc.).",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Numero de epocas.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho da imagem.")
    parser.add_argument("--batch", type=int, default=16, help="Tamanho do batch.")
    parser.add_argument("--conf", type=float, default=0.25, help="Limite de confianca para avaliacao.")
    parser.add_argument("--device", type=str, default="cpu", help="Dispositivo: 'cpu' ou '0' para a primeira GPU.")
    parser.add_argument("--workers", type=int, default=4, help="Num. de workers do dataloader (ajuste se travar no Windows).")
    parser.add_argument("--cache", action="store_true", help="Faz cache das imagens/labels em RAM para acelerar (se couber).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_eval(
        data_yaml=args.data,
        model_ckpt=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        device=args.device,
        workers=args.workers,
        cache=args.cache,
    )
