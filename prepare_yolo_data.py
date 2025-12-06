"""
Prepara o dataset de placas para Ultralytics (YOLOv11).

Passos:
- Le as anotacoes YOLO existentes em `dataset`.
- Reconstrui a string da placa (7 caracteres) para que nenhuma placa apareca em mais de um split.
- Seleciona uma amostra menor (configuravel) para treinar mais rapido.
- Divide em train/val/test no nivel da placa.
- Copia imagens e labels para a estrutura `data_yolo/images/{split}` e `data_yolo/labels/{split}`.
- Gera o arquivo `data_yolo/data.yaml` compativel com Ultralytics.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

RANDOM_SEED = 42

# Classes 0-34: digitos 0-9 seguidos de letras A-Y (35 classes)
CLASS_NAMES: List[str] = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")[:35]
ID_TO_CHAR = {i: ch for i, ch in enumerate(CLASS_NAMES)}


def decode_plate(label_path: Path) -> str:
    """
    Le um arquivo .txt no formato YOLO e reconstrui a placa
    ordenando os caracteres pelo centro X da bounding box.
    """
    coords: List[Tuple[float, int]] = []
    with label_path.open() as f:
        for line in f:
            cls, xc, yc, w, h = line.strip().split()
            coords.append((float(xc), int(cls)))
    coords.sort(key=lambda x: x[0])  # esquerda -> direita
    return "".join(ID_TO_CHAR.get(c, "?") for _, c in coords)


def group_by_plate(label_dir: Path) -> Dict[str, List[str]]:
    """Agrupa nomes de arquivos (stem) por placa reconstruida."""
    groups: Dict[str, List[str]] = {}
    for label_path in label_dir.glob("*.txt"):
        plate = decode_plate(label_path)
        stem = label_path.stem
        groups.setdefault(plate, []).append(stem)
    return groups


def select_subset(groups: Dict[str, List[str]], max_images: int) -> Dict[str, List[str]]:
    """
    Escolhe um subconjunto aleatorio de placas ate atingir ~max_images.
    Mantem todas as imagens de uma placa juntas.
    """
    plates = list(groups.items())
    random.shuffle(plates)
    selected: Dict[str, List[str]] = {}
    total = 0
    for plate, stems in plates:
        if total >= max_images:
            break
        selected[plate] = stems
        total += len(stems)
    return selected


def split_groups(
    selected: Dict[str, List[str]],
    train_ratio: float,
    val_ratio: float,
) -> Dict[str, List[str]]:
    """Divide as placas em train/val/test (restante)."""
    plates = list(selected.keys())
    random.shuffle(plates)
    n_train = int(len(plates) * train_ratio)
    n_val = int(len(plates) * val_ratio)
    train_set = set(plates[:n_train])
    val_set = set(plates[n_train : n_train + n_val])

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for plate, stems in selected.items():
        if plate in train_set:
            target = "train"
        elif plate in val_set:
            target = "val"
        else:
            target = "test"
        splits[target].extend(stems)
    return splits


def copy_split_files(
    split_data: Dict[str, List[str]],
    src_dir: Path,
    out_dir: Path,
) -> None:
    """Copia imagens/labels para a estrutura Ultralytics."""
    for split, stems in split_data.items():
        img_dst = out_dir / "images" / split
        lbl_dst = out_dir / "labels" / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            shutil.copy2(src_dir / f"{stem}.png", img_dst / f"{stem}.png")
            shutil.copy2(src_dir / f"{stem}.txt", lbl_dst / f"{stem}.txt")


def write_data_yaml(out_dir: Path) -> None:
    """Cria o data.yaml para Ultralytics."""
    import yaml  # lazy import para nao forcar dependencia se so gerar splits

    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    with (out_dir / "data.yaml").open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def prepare(
    src_dir: Path,
    out_dir: Path,
    subset_size: int,
    train_ratio: float,
    val_ratio: float,
) -> None:
    random.seed(RANDOM_SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Lendo rotulos em {src_dir} ...")
    groups = group_by_plate(src_dir)
    total_imgs = sum(len(v) for v in groups.values())
    print(f"Placas unicas: {len(groups)} | Imagens totais: {total_imgs}")

    print(f"Selecionando amostra de ate {subset_size} imagens ...")
    selected = select_subset(groups, subset_size)
    sel_imgs = sum(len(v) for v in selected.values())
    print(f"Amostra: {len(selected)} placas | {sel_imgs} imagens")

    print("Dividindo em train/val/test (nivel de placa) ...")
    splits = split_groups(selected, train_ratio, val_ratio)
    for split, stems in splits.items():
        print(f"{split}: {len(stems)} imagens")

    print(f"Copiando arquivos para {out_dir} ...")
    copy_split_files(splits, src_dir, out_dir)

    print("Gerando data.yaml ...")
    write_data_yaml(out_dir)
    print("Concluido.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preparar dataset para Ultralytics YOLOv11.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("dataset"),
        help="Pasta com os .png e .txt originais.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data_yolo"),
        help="Destino da estrutura YOLO (sera criada se nao existir).",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=8000,
        help="Numero aproximado de imagens a usar (mantem placas completas).",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Proporcao de placas para treino.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Proporcao de placas para validacao (testa usa o restante).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare(
        src_dir=args.src,
        out_dir=args.out,
        subset_size=args.subset,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
