# Projeto YOLOv11 - Placas Veiculares

Guia rapido para preparar o dataset, treinar e avaliar o modelo com Ultralytics.

## Requisitos
- Python 3.10+ (usa-se 3.13 aqui)
- Dependencias Python: `pip install ultralytics matplotlib seaborn pyyaml`
- Pasta do dataset: `dataset/` contendo pares `.png` + `.txt` no formato YOLO (classes 0-34 = 0-9 + A-Y)

## Passo a passo
1) Abra o terminal na raiz do projeto:  
   `cd C:\Users\paulo\Downloads\projetom3`

2) (Opcional) Ative o venv:  
   `.\.venv\Scripts\activate`

3) Prepare os splits (exemplo com 2000 imagens, 70/15/15):  
   ```
   python prepare_yolo_data.py --src dataset --subset 2000 --train_ratio 0.7 --val_ratio 0.15
   ```
   - Saida gerada em `data_yolo/` com `images/`, `labels/` e `data.yaml`.

4) Treine e avalie (CPU ou GPU se tiver, ajuste device):  
   ```
   python train_yolo.py --data data_yolo/data.yaml --model yolo11n.pt --epochs 20 --batch 8 --imgsz 640 --device cpu
   ```
   - Resultados em `runs/placas/yolo11/` (pesos `best.pt`, `confusion_matrix_custom.png`, `results.csv`).

## Dicas de desempenho
- Use `--device 0` para GPU.
- Aumente `--subset`, `--epochs` e `--batch` para melhor qualidade (conforme recurso).
- Se o dataset for pequeno, ajuste `--train_ratio` para garantir que haja imagens em val e test.

## Erros comuns
- `data_yolo/data.yaml does not exist`: rode o passo de preparacao novamente.
- `No images found in .../val`: aumente o dataset ou reduza `--train_ratio`/aumente `--val_ratio`.
- Caminho com espaco: passe o caminho absoluto entre aspas em `--data` ou `--src`.
