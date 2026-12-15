r"""Vérifie que l'OSNet exporté en ONNX (onnxruntime, Docker) redonne les apparences calculées par boxmot
(PyTorch, GPU Kaggle) : similarité cosinus entre les deux versions, sur les premières images d'un match.

Docker (console cmd, depuis le dossier du dépôt, une seule ligne) :
    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python scripts/verifier_osnet_onnx.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from apparence_onnx import ApparenceONNX  # noqa: E402


def main():
    depot = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", default="117093")
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--modele", type=Path, default=depot / "models" / "osnet_x1_0_soccertrack.onnx")
    parser.add_argument("--st", type=Path, default=Path("/app/st"))
    args = parser.parse_args()
    dets = np.loadtxt(depot / "results" / "detections" / "yolov8n_soccertrack" / f"{args.match}.txt",
                      delimiter=",", ndmin=2)
    ref = np.load(depot / "results" / "apparences" / "osnet_x1_0_soccertrack" / f"{args.match}.npy").astype(np.float32)
    reseau = ApparenceONNX(args.modele)
    cap = cv2.VideoCapture(str(args.st / "clips" / f"{args.match}.mp4"))
    cos = []
    for n in range(args.images):
        ok, image = cap.read()
        if not ok:
            break
        i = np.where(dets[:, 0] == n)[0]
        boites = np.column_stack([dets[i, 2], dets[i, 3], dets[i, 2] + dets[i, 4], dets[i, 3] + dets[i, 5]])
        cos.append((reseau.calculer(image, boites) * ref[i]).sum(axis=1))
    cos = np.concatenate(cos)
    print(f"{len(cos)} boîtes : similarité ONNX / PyTorch moyenne {cos.mean():.5f}, minimale {cos.min():.5f}")
    print("OK" if cos.min() > 0.99 else "ÉCART : vérifier le prétraitement ou l'export")


if __name__ == "__main__":
    main()
