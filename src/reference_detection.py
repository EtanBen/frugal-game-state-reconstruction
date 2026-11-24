r"""Référence de détection fp32 sur les extraits SoccerTrack v2 (étape 1 du pipeline).

Pour chaque match :
  1. la calibration (calibrations/<match>.json) donne la zone du terrain dans l'image ;
  2. on place les tuiles 640x640 du détecteur uniquement sur cette zone ;
  3. on détecte sur une image par seconde de l'extrait (240 images pour 4 min) ;
  4. on écarte les détections dont les pieds tombent hors du terrain (public, remplaçants) ;
  5. on compare aux boîtes annotées des 22 joueurs et on mesure le coût.

Mesures (par match, puis sur l'ensemble) :
  - rappel     : part des joueurs annotés retrouvés (IoU >= 0,5 ; et à 0,3 pour comparer au 29 oct.) ;
  - précision  : part des détections gardées qui correspondent à un joueur annoté
                 (les arbitres, non annotés, comptent comme des erreurs : la précision est donc sous-estimée) ;
  - AP50       : précision moyenne à IoU 0,5, résume le compromis rappel / précision sur tous les seuils de score ;
  - coût       : ms par image (médiane), secondes de calcul par minute de vidéo, nombre de tuiles, pic de RAM.

Utilisation (Docker, console cmd, depuis le dossier du dépôt) :
    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py
Options utiles : --matchs 117093 128057 · --images-par-seconde 1 · --controle (images de contrôle)
"""

import argparse
import csv
import os
try:
    import resource  # Linux seulement (Docker) ; absent sous Windows
except ImportError:
    resource = None
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from calibration import charger_calibration
from test_panorama import Detecteur, iou, nms

MATCHS = ["117092", "117093", "118575", "118576", "118577",
          "118578", "128057", "128058", "132831", "132877"]


def detecter(detecteur, image, tuiles, conf, iou_nms):
    t = detecteur.taille
    boites, scores = [], []
    for x0, y0 in tuiles:
        b, s = detecteur.detecter(image[y0:y0 + t, x0:x0 + t], conf)
        boites.append(b + np.array([x0, y0, x0, y0]))
        scores.append(s)
    boites = np.concatenate(boites) if boites else np.zeros((0, 4))
    scores = np.concatenate(scores) if scores else np.zeros(0)
    return nms(boites, scores, conf, iou_nms)


def apparier(gt, det, scores, seuil):
    """Appariement par score décroissant : renvoie, pour chaque détection, True si elle retrouve un joueur."""
    ok = np.zeros(len(det), dtype=bool)
    if len(gt) == 0 or len(det) == 0:
        return ok
    m = iou(gt, det)
    libre = np.ones(len(gt), dtype=bool)
    for j in np.argsort(-scores):
        candidats = np.where(libre & (m[:, j] >= seuil))[0]
        if len(candidats):
            i = candidats[np.argmax(m[candidats, j])]
            libre[i] = False
            ok[j] = True
    return ok


def ap(scores, vrais, nb_gt):
    """Précision moyenne (interpolation sur tous les points)."""
    if nb_gt == 0 or len(scores) == 0:
        return 0.0
    ordre = np.argsort(-scores)
    tp = np.cumsum(vrais[ordre])
    fp = np.cumsum(~vrais[ordre])
    rappel = tp / nb_gt
    precision = tp / (tp + fp)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    r = np.concatenate([[0], rappel])
    return float(np.sum((r[1:] - r[:-1]) * precision))


def controle(image, calib, tuiles, taille, gt, det, garde, chemin):
    """Image de contrôle : zone du terrain (vert), tuiles (bleu), joueurs annotés (blanc),
    détections gardées (rouge) et écartées hors terrain (gris)."""
    copie = (image * 0.6).astype(np.uint8)
    masque, xs, ys = calib.masque_terrain(marge=0.0, pas=8)
    contour = cv2.resize(masque.astype(np.uint8) * 255, (len(xs) * 8, len(ys) * 8),
                         interpolation=cv2.INTER_NEAREST)[:image.shape[0], :image.shape[1]]
    cnts, _ = cv2.findContours(contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(copie, cnts, -1, (0, 255, 0), 3)
    for x0, y0 in tuiles:
        cv2.rectangle(copie, (x0, y0), (x0 + taille, y0 + taille), (255, 128, 0), 3)
    for b in gt:
        cv2.rectangle(copie, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (255, 255, 255), 2)
    for b, g in zip(det, garde):
        couleur = (0, 0, 255) if g else (128, 128, 128)
        cv2.rectangle(copie, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), couleur, 2)
    cv2.imwrite(str(chemin), copie, [cv2.IMWRITE_JPEG_QUALITY, 85])


def evaluer_match(match, args, detecteur):
    calib = charger_calibration(args.calibrations, match)
    tuiles = calib.placement_tuiles(detecteur.taille, args.chevauchement, args.marge_tuiles,
                                    args.marge_haut, args.marge_bas)
    gt_brut = np.loadtxt(args.st / f"{match}.txt", delimiter=",")
    capture = cv2.VideoCapture(str(args.st / "clips" / f"{match}.mp4"))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    pas = max(int(round(fps / args.images_par_seconde)), 1)
    image_controle = (total // pas) // 2

    temps, nb_gt, nb_det_brut = [], 0, 0
    tous_scores, vrais50, vrais30 = [], [], []
    nb_garde_conf = {"tp50": 0, "tp30": 0, "det": 0}
    numero, traitees = 0, 0
    while numero < total:
        if numero % pas:
            ok = capture.grab()
        else:
            ok, image = capture.read()
        if not ok:
            break
        if numero % pas == 0:
            g = gt_brut[gt_brut[:, 0] == numero]
            gt = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
            if traitees == 0:
                detecter(detecteur, image, tuiles, args.conf, args.iou_nms)  # chauffe
            debut = time.perf_counter()
            det, scores = detecter(detecteur, image, tuiles, args.conf, args.iou_nms)
            pieds = np.column_stack([(det[:, 0] + det[:, 2]) / 2, det[:, 3]]) if len(det) else np.zeros((0, 2))
            garde = calib.dans_terrain(pieds, args.marge_terrain) if len(det) else np.zeros(0, dtype=bool)
            temps.append((time.perf_counter() - debut) * 1000)
            if args.controle and traitees == image_controle:
                controle(image, calib, tuiles, detecteur.taille, gt, det, garde,
                         args.sortie / f"controle_{match}.jpg")
            nb_det_brut += len(det)
            det, scores = det[garde], scores[garde]
            v50 = apparier(gt, det, scores, 0.5)
            v30 = apparier(gt, det, scores, 0.3)
            nb_gt += len(gt)
            tous_scores.append(scores)
            vrais50.append(v50)
            vrais30.append(v30)
            traitees += 1
        numero += 1
    capture.release()

    scores = np.concatenate(tous_scores) if tous_scores else np.zeros(0)
    v50 = np.concatenate(vrais50) if vrais50 else np.zeros(0, dtype=bool)
    v30 = np.concatenate(vrais30) if vrais30 else np.zeros(0, dtype=bool)
    med = statistics.median(temps)
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "match": match, "modele": args.modele.name, "images": traitees,
        "taille_image": f"{calib.largeur}x{calib.hauteur}", "tuiles": len(tuiles),
        "rappel_50": round(v50.sum() / max(nb_gt, 1), 3),
        "precision_50": round(v50.sum() / max(len(v50), 1), 3),
        "rappel_30": round(v30.sum() / max(nb_gt, 1), 3),
        "ap50": round(ap(scores, v50, nb_gt), 3),
        "det_par_image_avant_filtre": round(nb_det_brut / max(traitees, 1), 1),
        "det_par_image_apres_filtre": round(len(v50) / max(traitees, 1), 1),
        "ms_par_image_med": round(med, 1),
        "s_calcul_par_min_video": round(med / 1000 * fps * 60, 1),
        "ram_pic_mo": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0) if resource else None,
        "threads": args.threads or os.cpu_count(),
        "_scores": scores, "_v50": v50, "_nb_gt": nb_gt, "_tp50": int(v50.sum()), "_tp30": int(v30.sum()),
        "_temps": temps,
    }


def main():
    parser = argparse.ArgumentParser(description="Référence de détection fp32 (tuiles placées par la calibration)")
    parser.add_argument("--st", type=Path, default=Path("/app/st"), help="dossier mot/ de SoccerTrack v2")
    parser.add_argument("--calibrations", type=Path, default=Path("calibrations"))
    parser.add_argument("--modele", type=Path, default=Path("models/yolov8n_fp32.onnx"))
    parser.add_argument("--matchs", nargs="+", default=MATCHS)
    parser.add_argument("--images-par-seconde", type=float, default=1.0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-nms", type=float, default=0.45)
    parser.add_argument("--chevauchement", type=int, default=64, help="recouvrement des tuiles (px)")
    parser.add_argument("--marge-tuiles", type=float, default=0.0, help="marge autour du terrain pour les tuiles (m)")
    parser.add_argument("--marge-haut", type=int, default=40, help="marge au-dessus du terrain pour les tuiles (px)")
    parser.add_argument("--marge-bas", type=int, default=40, help="marge sous le terrain pour les tuiles (px)")
    parser.add_argument("--marge-terrain", type=float, default=3.0, help="marge pour garder une détection (m)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--sortie", type=Path, default=Path("results/detection"))
    parser.add_argument("--controle", action="store_true", help="enregistre une image de contrôle par match")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)

    detecteur = Detecteur(args.modele, args.threads)
    chemin_csv = args.sortie / f"reference_{args.modele.stem}.csv"
    champs = None
    lignes = []
    print(f"{'match':7s} {'tuiles':>6s} {'rappel50':>9s} {'précision50':>12s} {'AP50':>6s} {'rappel30':>9s} "
          f"{'det/img':>14s} {'ms/img':>7s} {'s/min':>6s}")
    for m in args.matchs:
        r = evaluer_match(m, args, detecteur)
        lignes.append(r)
        public = {k: v for k, v in r.items() if not k.startswith("_")}
        if champs is None:
            champs = list(public)
            nouveau = not chemin_csv.exists()
        with chemin_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=champs)
            if nouveau:
                w.writeheader()
                nouveau = False
            w.writerow(public)
        print(f"{m:7s} {r['tuiles']:6d} {r['rappel_50']:9.1%} {r['precision_50']:12.1%} {r['ap50']:6.3f} "
              f"{r['rappel_30']:9.1%} {r['det_par_image_avant_filtre']:6.1f} -> {r['det_par_image_apres_filtre']:4.1f} "
              f"{r['ms_par_image_med']:7.0f} {r['s_calcul_par_min_video']:6.0f}")

    # Ensemble des matchs traités
    scores = np.concatenate([r["_scores"] for r in lignes])
    v50 = np.concatenate([r["_v50"] for r in lignes])
    nb_gt = sum(r["_nb_gt"] for r in lignes)
    temps = [t for r in lignes for t in r["_temps"]]
    med = statistics.median(temps)
    print(f"\nEnsemble ({len(lignes)} matchs, {sum(r['images'] for r in lignes)} images) : "
          f"rappel50 {sum(r['_tp50'] for r in lignes) / nb_gt:.1%}, "
          f"précision50 {v50.sum() / max(len(v50), 1):.1%}, AP50 {ap(scores, v50, nb_gt):.3f}, "
          f"rappel30 {sum(r['_tp30'] for r in lignes) / nb_gt:.1%}, "
          f"{med:.0f} ms/image, {med / 1000 * 25 * 60:.0f} s de calcul par minute de vidéo")
    print(f"Résultats ajoutés dans {chemin_csv}")


if __name__ == "__main__":
    main()
