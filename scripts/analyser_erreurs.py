r"""Analyse des erreurs du détecteur à partir des fichiers de détections (sans relancer le réseau).

Pour chaque image d'un match, au seuil d'utilisation (0,25 par défaut) :
  - appariement par score décroissant avec les joueurs annotés (IoU >= 0,5), comme la mesure ;
  - chaque détection en trop (faux positif) est rangée dans une catégorie :
      mal placée   : recouvre (0,1 <= IoU < 0,5) un joueur non retrouvé
                     (le joueur est vu, mais la boîte est trop grande, coupée ou décalée) ;
      doublon      : sinon, recouvre (IoU >= 0,1) un joueur déjà retrouvé par une autre détection
                     (deux boîtes pour un joueur, souvent à la jonction de deux tuiles) ;
      isolée       : ne recouvre aucun joueur annoté (IoU < 0,1) :
                     personne non annotée (arbitre, juge de touche) ou fausse alarme ;
  - chaque joueur raté (faux négatif) : « boîte mal placée » s'il y a une détection à IoU >= 0,1,
    sinon « aucune détection ».

On regarde aussi si les doublons tombent dans une zone de recouvrement de deux tuiles,
et on enregistre une planche d'images (--planche) avec des exemples découpés de chaque catégorie.

Utilisation (console, depuis le dossier du dépôt) :
    python scripts/analyser_erreurs.py --detections results/detections/yolov8n_soccertrack --planche
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration import charger_calibration  # noqa: E402
from detection import JEUX, lire_detections  # noqa: E402
from test_panorama import iou  # noqa: E402

VIDE = (np.zeros((0, 4)), np.zeros(0))


def analyser_image(gt, det, scores):
    """Renvoie (catégorie de chaque détection, catégorie de chaque joueur annoté)."""
    cat_det = np.array(["juste"] * len(det), dtype=object)
    cat_gt = np.array(["retrouve"] * len(gt), dtype=object)
    if len(det) == 0:
        cat_gt[:] = "aucune detection"
        return cat_det, cat_gt
    m = iou(gt, det) if len(gt) else np.zeros((0, len(det)))
    libre = np.ones(len(gt), dtype=bool)
    for j in np.argsort(-scores):
        cand = np.where(libre & (m[:, j] >= 0.5))[0]
        if len(cand):
            libre[cand[np.argmax(m[cand, j])]] = False
        else:
            cat_det[j] = "?"
    for j in np.where(cat_det == "?")[0]:
        col = m[:, j]
        if len(gt) and np.any(libre & (col >= 0.1)):
            cat_det[j] = "mal placee"
        elif len(gt) and np.any(~libre & (col >= 0.1)):
            cat_det[j] = "doublon"
        else:
            cat_det[j] = "isolee"
    for i in np.where(libre)[0]:
        cat_gt[i] = "boite mal placee" if np.any(m[i] >= 0.1) else "aucune detection"
    return cat_det, cat_gt


def zones_recouvrement(tuiles, taille):
    """Bandes verticales et horizontales couvertes par au moins deux tuiles."""
    xs = sorted({x for x, _ in tuiles})
    zx = [(b, a + taille) for a, b in zip(xs, xs[1:]) if b < a + taille]
    return zx


def dans_recouvrement(boite, zx):
    cx = (boite[0] + boite[2]) / 2
    return any(a - 16 <= cx <= b + 16 for a, b in zx)


def planche(exemples, chemin_video, chemin, par_cat=8):
    """Découpe des exemples (contexte autour de la boîte) et les assemble en une planche par catégorie."""
    capture = cv2.VideoCapture(str(chemin_video))
    lignes = []
    for cat, liste in exemples.items():
        vignettes = []
        for n, boite, gt in liste[:par_cat]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, image = capture.read()
            if not ok:
                continue
            x1, y1, x2, y2 = boite
            w, h = x2 - x1, y2 - y1
            c = max(w, h) * 1.6 + 40
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            a, b = int(max(cx - c, 0)), int(max(cy - c, 0))
            e, f = int(min(cx + c, image.shape[1])), int(min(cy + c, image.shape[0]))
            vue = image[b:f, a:e].copy()
            for g in gt:
                cv2.rectangle(vue, (int(g[0] - a), int(g[1] - b)), (int(g[2] - a), int(g[3] - b)), (255, 255, 255), 1)
            cv2.rectangle(vue, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (0, 0, 255), 2)
            vue = cv2.resize(vue, (200, 200))
            cv2.putText(vue, f"img {n}", (4, 194), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            vignettes.append(vue)
        if not vignettes:
            continue
        while len(vignettes) < par_cat:
            vignettes.append(np.zeros((200, 200, 3), np.uint8))
        bandeau = np.zeros((30, 200 * par_cat, 3), np.uint8)
        cv2.putText(bandeau, f"{cat} (rouge = detection, blanc = joueurs annotes)", (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        lignes += [bandeau, np.hstack(vignettes)]
    capture.release()
    if lignes:
        cv2.imwrite(str(chemin), np.vstack(lignes), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, default=racine / "results/detections/yolov8n_soccertrack")
    parser.add_argument("--st", type=Path, default=racine.parent / "data/SoccerTrackV2/mot")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--matchs", nargs="+", default=JEUX["validation"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--pas", type=int, default=1, help="une image sur pas (1 = toutes)")
    parser.add_argument("--planche", action="store_true", help="enregistre une planche d'exemples par match")
    parser.add_argument("--sortie", type=Path, default=racine / "results/analyse_erreurs")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    total_det, total_gt, total_img = Counter(), Counter(), 0
    for match in args.matchs:
        dets = lire_detections(args.detections / f"{match}.txt", args.conf)
        gt_brut = np.loadtxt(args.st / f"{match}.txt", delimiter=",")
        calib = charger_calibration(args.calibrations, match)
        zx = zones_recouvrement(calib.placement_tuiles(640, 64, 0.0, 40, 40), 640)
        c_det, c_gt, doublons_jonction, isolees_par_image = Counter(), Counter(), 0, Counter()
        exemples = {"doublon": [], "mal placee": [], "isolee": [], "joueur rate": []}
        images = range(0, int(gt_brut[:, 0].max()) + 1, args.pas)
        for n in images:
            g = gt_brut[gt_brut[:, 0] == n]
            gt = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
            det, sc = dets.get(n, VIDE)
            cd, cg = analyser_image(gt, det, sc)
            c_det.update(cd)
            c_gt.update(cg)
            isolees_par_image[int(np.sum(cd == "isolee"))] += 1
            for j in np.where(cd == "doublon")[0]:
                doublons_jonction += dans_recouvrement(det[j], zx)
            for cat in ("doublon", "mal placee", "isolee"):
                for j in np.where(cd == cat)[0]:
                    exemples[cat].append((n, det[j], gt))
            for i in np.where(cg != "retrouve")[0]:
                exemples["joueur rate"].append((n, gt[i], gt))
        nb_img = len(images)
        fp = sum(v for k, v in c_det.items() if k != "juste")
        fn = sum(v for k, v in c_gt.items() if k != "retrouve")
        print(f"\n== {match} : {nb_img} images, {sum(c_det.values())} détections, {sum(c_gt.values())} joueurs annotés")
        print(f"   rappel {c_gt['retrouve'] / sum(c_gt.values()):.1%}, précision {c_det['juste'] / sum(c_det.values()):.1%}")
        print(f"   détections en trop : {fp / nb_img:.2f} par image")
        for k in ("isolee", "doublon", "mal placee"):
            print(f"     {k:12s} {c_det[k] / nb_img:5.2f} par image ({c_det[k] / max(fp, 1):5.1%})")
        print(f"     doublons dans une zone de recouvrement de tuiles : {doublons_jonction / max(c_det['doublon'], 1):.0%}")
        print(f"   images avec 0 / 1 / 2 / 3+ détections isolées : "
              f"{isolees_par_image[0] / nb_img:.0%} / {isolees_par_image[1] / nb_img:.0%} / "
              f"{isolees_par_image[2] / nb_img:.0%} / {sum(v for k, v in isolees_par_image.items() if k >= 3) / nb_img:.0%}")
        print(f"   joueurs ratés : {fn / nb_img:.2f} par image")
        for k in ("aucune detection", "boite mal placee"):
            print(f"     {k:17s} {c_gt[k] / nb_img:5.2f} par image ({c_gt[k] / max(fn, 1):5.1%})")
        if args.planche:
            for k in exemples:
                rng.shuffle(exemples[k])
            planche(exemples, args.st / "clips" / f"{match}.mp4", args.sortie / f"planche_{match}.jpg")
        total_det.update(c_det)
        total_gt.update(c_gt)
        total_img += nb_img

    fp = sum(v for k, v in total_det.items() if k != "juste")
    print(f"\n== Ensemble : {total_img} images, détections en trop {fp / total_img:.2f} par image : "
          + ", ".join(f"{k} {total_det[k] / max(fp, 1):.0%}" for k in ("isolee", "doublon", "mal placee")))


if __name__ == "__main__":
    main()
