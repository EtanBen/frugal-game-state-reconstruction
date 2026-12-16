r"""Coût de la pipeline de référence complète, étape par étape (référence pour les leviers frugaux).

Mesuré dans Docker (onnxruntime pour les deux réseaux, comme la référence de détection), sur les matchs de
validation, en suivant la règle de mesure du 24 nov. (secteur, mode Équilibré, rien d'autre qui calcule,
PC reposé, variantes comparées dans la même séance).

    par image (moyenne sur --images images régulièrement espacées) :
      lecture     décodage d'une image de la vidéo (4096 x 1080)
      détection   YOLOv8n affiné, tuiles, fusion, filtre du terrain (src/detection.py)
      apparence   OSNet x1.0 réentraîné en ONNX sur toutes les détections de l'image (src/apparence_onnx.py)
      suivi       ByteTrack + apparence + chevauchements, sur 30 s consécutives (src/track.py)
    par extrait de 4 min (une fois, après coup) :
      recollage   src/recoller.py
      équipes     couleurs des maillots, 1 image par seconde, relecture de la vidéo (src/equipes.py)
    -> minutes de calcul par minute de vidéo, et facteur par rapport au temps réel.

Docker (console cmd, depuis le dossier du dépôt, une seule ligne) :
    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/mesurer_pipeline.py --commit <commit>
Résultats ajoutés dans results/mesures_pipeline.csv.
"""

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from apparence_onnx import ApparenceONNX
from calibration import charger_calibration
from detection import DetecteurTerrain, commit_git, lire_detections, matchs_du_jeu
from equipes import couleurs
from evaluer_suivi import ajouter_csv
from recoller import chaines, morceaux, REGLAGE
from track import ByteTrack

FPS = 25.0


def mesurer_suivi(match, racine, n_images=750):
    """Temps du suivi seul, avec les réglages par défaut de track.py (apparence), sur n_images consécutives."""
    chemin = racine / "results" / "detections" / "yolov8n_soccertrack" / f"{match}.txt"
    brut = np.loadtxt(chemin, delimiter=",", ndmin=2)
    vect = np.load(racine / "results" / "apparences" / "osnet_x1_0_soccertrack" / f"{match}.npy").astype(np.float32)
    garde = brut[:, 6] >= 0.1
    brut, vect = brut[garde], vect[garde]
    suivi = ByteTrack(seuil_haut=0.5, seuil_bas=0.1, iou_min=0.2, iou_min2=0.5, expansion=1.0,
                      max_perdue=int(5 * FPS), poids_apparence=1.0, ema=0.95, chevauchement=0.3, poids_chevauche=0.5)
    temps = []
    for n in range(n_images):
        i = brut[:, 0] == n
        b = np.column_stack([brut[i, 2], brut[i, 3], brut[i, 2] + brut[i, 4], brut[i, 3] + brut[i, 5]])
        t0 = time.perf_counter()
        suivi.etape(b, brut[i, 6], None, vect[i])
        temps.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(temps[25:]))


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--st", type=Path, default=Path("/app/st"))
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--modele", type=Path, default=racine / "models" / "yolov8n_soccertrack.onnx")
    parser.add_argument("--reid", type=Path, default=racine / "models" / "osnet_x1_0_soccertrack.onnx")
    parser.add_argument("--images", type=int, default=120, help="images mesurées par match (régulièrement espacées)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--matchs", nargs="+", default=matchs_du_jeu("validation"))
    parser.add_argument("--commit", default=None)
    parser.add_argument("--sortie", type=Path, default=racine / "results" / "mesures_pipeline.csv")
    args = parser.parse_args()
    reid = ApparenceONNX(args.reid, args.threads)
    lignes = []
    for m in args.matchs:
        det = DetecteurTerrain(args.modele, charger_calibration(args.calibrations, m), args.threads)
        cap = cv2.VideoCapture(str(args.st / "clips" / f"{m}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pas = max(total // args.images, 1)
        lecture, detection, apparence, boites_par_image = [], [], [], []
        n, chauffe = 0, True
        while n < total and len(detection) < args.images:
            if n % pas:
                if not cap.grab():
                    break
                n += 1
                continue
            t0 = time.perf_counter()
            ok, image = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break
            if chauffe:  # première inférence plus lente
                b, _ = det.detecter(image, 0.1)
                reid.calculer(image, b)
                chauffe = False
            t2 = time.perf_counter()
            b, _ = det.detecter(image, 0.1)
            t3 = time.perf_counter()
            reid.calculer(image, b)
            t4 = time.perf_counter()
            lecture.append((t1 - t0) * 1000); detection.append((t3 - t2) * 1000); apparence.append((t4 - t3) * 1000)
            boites_par_image.append(len(b))
            n += 1
        cap.release()
        suivi = mesurer_suivi(m, racine)
        pistes = racine / "results" / "suivi" / "apparence" / "fichier_k1"
        pos = np.loadtxt(pistes / f"{m}_positions_brutes.csv", delimiter=",", skiprows=1, ndmin=2)
        vec = np.load(pistes / f"{m}_apparences.npy").astype(np.float32)
        t0 = time.perf_counter()
        chaines(morceaux(pos, vec), **REGLAGE)
        recollage = time.perf_counter() - t0
        t0 = time.perf_counter()
        couleurs(racine / "results" / "suivi" / "apparence" / "fichier_k1_recolle" / f"{m}.txt",
                 args.st / "clips" / f"{m}.mp4")
        equipes = time.perf_counter() - t0
        minutes = total / FPS / 60
        par_image = np.mean(lecture) + np.mean(detection) + np.mean(apparence) + suivi
        calcul_par_minute = (par_image / 1000 * FPS * 60) + (recollage + equipes) / minutes  # secondes
        ligne = {"date": datetime.now().isoformat(timespec="seconds"), "match": m,
                 "commit": args.commit or commit_git(racine), "threads": args.threads or os.cpu_count(),
                 "sans_attente_onnx": os.environ.get("PER_ORT_SANS_ATTENTE") == "1",
                 "images": len(detection), "boites_par_image": round(float(np.mean(boites_par_image)), 1),
                 "lecture_ms": round(float(np.mean(lecture)), 1), "detection_ms": round(float(np.mean(detection)), 1),
                 "apparence_ms": round(float(np.mean(apparence)), 1), "suivi_ms": round(suivi, 1),
                 "recollage_s_par_extrait": round(recollage, 1), "equipes_s_par_extrait": round(equipes, 1),
                 "total_ms_par_image": round(par_image, 1),
                 "minutes_de_calcul_par_minute_de_video": round(calcul_par_minute / 60, 2)}
        lignes.append(ligne)
        print(f"{m} : lecture {ligne['lecture_ms']} ms, détection {ligne['detection_ms']} ms, "
              f"apparence {ligne['apparence_ms']} ms ({ligne['boites_par_image']} boîtes), suivi {ligne['suivi_ms']} ms "
              f"par image ; recollage {ligne['recollage_s_par_extrait']} s, équipes {ligne['equipes_s_par_extrait']} s "
              f"par extrait -> {ligne['minutes_de_calcul_par_minute_de_video']} min de calcul par minute de vidéo")
    ajouter_csv(args.sortie, lignes)
    print(f"Résultats ajoutés dans {args.sortie}")


if __name__ == "__main__":
    main()
