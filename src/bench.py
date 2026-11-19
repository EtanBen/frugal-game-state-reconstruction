"""Banc de mesure du coût de calcul d'un modèle ONNX sur CPU.

Mesure, sur une vidéo, la latence de prétraitement et d'inférence, le pic de RAM,
et ajoute une ligne dans un fichier CSV avec la description de la machine.

Usage :
    python src/bench.py --model models/yolov8n_fp32.onnx --video data/clip.mp4 \
        --tag fp32_ref --stride 1

Remarques :
- --stride k traite une image sur k (sous-échantillonnage temporel).
- Le décodage de la vidéo n'est pas compté dans le coût du modèle.
- Cette première version ne mesure pas encore le post-traitement (NMS) ni le suivi :
  ils s'ajouteront quand le pipeline sera complet.
"""

import argparse
import csv
import os
import resource
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def infos_machine() -> dict:
    """Description de la machine, indispensable pour documenter les mesures."""
    cpu = "inconnu"
    ram_go = None
    try:
        for ligne in Path("/proc/cpuinfo").read_text().splitlines():
            if ligne.startswith("model name"):
                cpu = ligne.split(":", 1)[1].strip()
                break
        for ligne in Path("/proc/meminfo").read_text().splitlines():
            if ligne.startswith("MemTotal"):
                ram_go = round(int(ligne.split()[1]) / 1024 / 1024, 1)
                break
    except OSError:
        pass
    return {"cpu": cpu, "coeurs_logiques": os.cpu_count(), "ram_totale_go": ram_go}


def pretraiter(frame: np.ndarray, hauteur: int, largeur: int) -> np.ndarray:
    """BGR -> RGB, redimensionnement, normalisation, format NCHW float32.

    Simple redimensionnement (sans bandes noires) : suffisant pour mesurer la vitesse.
    L'évaluation de la précision demandera un letterbox identique à l'entraînement.
    """
    image = cv2.resize(frame, (largeur, hauteur))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tenseur = image.astype(np.float32) / 255.0
    return np.ascontiguousarray(tenseur.transpose(2, 0, 1)[None])


def main() -> None:
    parser = argparse.ArgumentParser(description="Banc de mesure CPU (ONNX Runtime)")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640, help="utilisé si l'entrée est dynamique")
    parser.add_argument("--threads", type=int, default=0, help="0 = choix automatique")
    parser.add_argument("--stride", type=int, default=1, help="1 image sur k")
    parser.add_argument("--max-frames", type=int, default=250, help="images traitées au maximum")
    parser.add_argument("--warmup", type=int, default=10, help="passes de chauffe non comptées")
    parser.add_argument("--tag", default="essai", help="nom de la configuration")
    parser.add_argument("--out", type=Path, default=Path("results/bench.csv"))
    args = parser.parse_args()

    options = ort.SessionOptions()
    if args.threads > 0:
        options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"]
    )
    entree = session.get_inputs()[0]
    forme = entree.shape  # [N, C, H, W], parfois dynamique
    hauteur = forme[2] if isinstance(forme[2], int) else args.imgsz
    largeur = forme[3] if isinstance(forme[3], int) else args.imgsz

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Vidéo illisible : {args.video}")
    fps_video = capture.get(cv2.CAP_PROP_FPS) or 25.0

    ok, premiere = capture.read()
    if not ok:
        raise SystemExit("Aucune image lue dans la vidéo")
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Chauffe : stabilise les caches et les allocations avant de chronométrer.
    tenseur = pretraiter(premiere, hauteur, largeur)
    for _ in range(args.warmup):
        session.run(None, {entree.name: tenseur})

    t_pre, t_inf = [], []
    indice = 0
    while len(t_inf) < args.max_frames:
        if not capture.grab():
            break
        if indice % args.stride == 0:
            ok, frame = capture.retrieve()
            if ok:
                debut = time.perf_counter()
                tenseur = pretraiter(frame, hauteur, largeur)
                milieu = time.perf_counter()
                session.run(None, {entree.name: tenseur})
                fin = time.perf_counter()
                t_pre.append((milieu - debut) * 1000)
                t_inf.append((fin - milieu) * 1000)
        indice += 1
    capture.release()

    if not t_inf:
        raise SystemExit("Aucune image traitée")

    total = [a + b for a, b in zip(t_pre, t_inf)]
    med_total = statistics.median(total)
    images_par_seconde_video = fps_video / args.stride
    ligne = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag,
        "modele": args.model.name,
        "taille_modele_mo": round(args.model.stat().st_size / 1024 / 1024, 1),
        "entree": f"{largeur}x{hauteur}",
        "stride": args.stride,
        "threads": args.threads if args.threads > 0 else "auto",
        "images_traitees": len(t_inf),
        "pretraitement_ms_med": round(statistics.median(t_pre), 2),
        "inference_ms_med": round(statistics.median(t_inf), 2),
        "inference_ms_p95": round(float(np.percentile(t_inf, 95)), 2),
        "images_par_s": round(1000 / med_total, 2),
        "secondes_calcul_par_minute_video": round(
            med_total / 1000 * images_par_seconde_video * 60, 1
        ),
        # ru_maxrss est en Ko sous Linux : pic de mémoire du processus entier.
        "ram_pic_mo": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "onnxruntime": ort.__version__,
        **infos_machine(),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not args.out.exists()
    with args.out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            writer.writeheader()
        writer.writerow(ligne)

    for cle, valeur in ligne.items():
        print(f"{cle:36s} {valeur}")


if __name__ == "__main__":
    main()
