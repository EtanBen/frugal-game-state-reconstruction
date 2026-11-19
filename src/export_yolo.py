"""Exporte un détecteur YOLO pré-entraîné (COCO) au format ONNX fp32.

Usage (dans le conteneur "export") :
    python src/export_yolo.py --weights yolov8n.pt --imgsz 640 --out models/yolov8n_fp32.onnx

Les poids sont téléchargés automatiquement par ultralytics au premier lancement.
La classe qui nous intéresse est "person" (classe 0 de COCO) : pas de ré-entraînement.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO vers ONNX (fp32)")
    parser.add_argument("--weights", default="yolov8n.pt", help="poids pré-entraînés")
    parser.add_argument("--imgsz", type=int, default=640, help="taille d'entrée (carrée)")
    parser.add_argument("--out", type=Path, default=Path("models/yolov8n_fp32.onnx"))
    args = parser.parse_args()

    model = YOLO(args.weights)
    exporte = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, opset=12)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exporte), str(args.out))
    print(f"[OK] modèle exporté : {args.out}")


if __name__ == "__main__":
    main()
