r"""Projection des joueurs en mètres : bloc 3 du pipeline.

Entrée : un fichier au format MOT, une ligne par boîte :
    image, id, x, y, w, h, score, -1, -1, -1
  - pistes du suivi (id = numéro du joueur, score = -1) ;
  - ou fichier de détections (id = -1, score du détecteur) ;
  - ou annotations SoccerTrack (pistes parfaites, pour tester).
Pour chaque boîte : pieds = milieu du bas de la boîte (pixels) -> calibration du match -> (x, y) en mètres,
origine au coin du terrain (x de 0 à 105 m, y de 0 à 68 m, comme les points annotés de la calibration ;
y = 0 sur la ligne de touche opposée à la caméra, y = 68 côté caméra).

    boîte ──> pieds (milieu du bas) ──> distorsion corrigée ──> homographie ──> (x m, y m)

Sortie : CSV  image, id, x_m, y_m, score  (une ligne par boîte projetée).

Évaluation (--evaluer) : écart en mètres entre les pieds de nos boîtes et ceux des boîtes annotées
appariées (IoU >= 0,5), projetés avec la même calibration. On mesure ainsi l'erreur due à la détection
(et au suivi) seule ; l'erreur de la calibration elle-même (environ 0,75 m) est mesurée à part.
Choix du 24 nov. : les positions du fournisseur (raw/*_tracker_box_data.xml) s'écartent d'environ 3,5 m
de notre calibration, avec une déformation systématique ; elles ne servent donc pas de référence.

Utilisation (console, depuis le dossier du dépôt) :
    python src/projection.py --match 117093 --entree results/detections/yolov8n_soccertrack/117093.txt --evaluer
    python src/projection.py --match 117093 --entree ../data/SoccerTrackV2/mot/117093.txt   (annotations : test)
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from calibration import charger_calibration


def lire_mot(chemin, conf=0.0):
    """Fichier MOT -> tableau (N, 7) : image, id, x1, y1, x2, y2, score.
    Les lignes de score -1 (pistes, annotations) sont toujours gardées ; les autres si score >= conf."""
    d = np.loadtxt(chemin, delimiter=",", ndmin=2)
    if d.shape[1] < 7:
        d = np.c_[d, -np.ones(len(d))]
    d = d[(d[:, 6] == -1) | (d[:, 6] >= conf)]
    return np.c_[d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 2] + d[:, 4], d[:, 3] + d[:, 5], d[:, 6]]


def pieds(boites):
    """Boîtes (x1, y1, x2, y2) -> pieds (milieu du bas)."""
    return np.column_stack([(boites[:, 0] + boites[:, 2]) / 2, boites[:, 3]])


def projeter(calib, boites):
    """Boîtes -> positions (N, 2) en mètres ; NaN pour un point non projetable (derrière la caméra)."""
    if len(boites) == 0:
        return np.zeros((0, 2))
    pos, valides = calib.vers_terrain(pieds(boites))
    pos[~valides] = np.nan
    return pos


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def apparier(gt, det, scores, seuil=0.5):
    """Paires (i annoté, j détection), par score décroissant, comme la mesure de la détection."""
    if len(gt) == 0 or len(det) == 0:
        return []
    m = iou(gt, det)
    libre = np.ones(len(gt), dtype=bool)
    paires = []
    for j in np.argsort(-scores):
        cand = np.where(libre & (m[:, j] >= seuil))[0]
        if len(cand):
            i = cand[np.argmax(m[cand, j])]
            libre[i] = False
            paires.append((i, j))
    return paires


def evaluer(calib, donnees, gt, pas):
    """Écarts en mètres (et position annotée correspondante) pour les boîtes appariées aux annotations."""
    ecarts, positions = [], []
    for n in range(0, int(gt[:, 0].max()) + 1, pas):
        g = gt[gt[:, 0] == n]
        d = donnees[donnees[:, 0] == n]
        paires = apparier(g[:, 2:6], d[:, 2:6], d[:, 6])
        if not paires:
            continue
        i, j = map(np.array, zip(*paires))
        p_gt, p_det = projeter(calib, g[i, 2:6]), projeter(calib, d[j, 2:6])
        ok = ~np.isnan(p_gt[:, 0]) & ~np.isnan(p_det[:, 0])
        ecarts.append(np.hypot(*(p_det[ok] - p_gt[ok]).T))
        positions.append(p_gt[ok])
    return np.concatenate(ecarts), np.vstack(positions)


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", required=True)
    parser.add_argument("--entree", type=Path, required=True, help="pistes, détections ou annotations (format MOT)")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--conf", type=float, default=0.25, help="seuil de score (détections seulement)")
    parser.add_argument("--sortie", type=Path, default=None, help="CSV des positions (défaut : results/projection/)")
    parser.add_argument("--evaluer", action="store_true", help="écart en mètres avec les boîtes annotées")
    parser.add_argument("--annotations", type=Path, default=None, help="défaut : ../data/SoccerTrackV2/mot/<match>.txt")
    parser.add_argument("--pas", type=int, default=1, help="évaluation sur une image sur pas")
    args = parser.parse_args()

    calib = charger_calibration(args.calibrations, args.match)
    donnees = lire_mot(args.entree, args.conf)
    pos = projeter(calib, donnees[:, 2:6])
    sortie = args.sortie or racine / "results" / "projection" / f"{args.entree.parent.name}_{args.match}_positions.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with sortie.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "id", "x_m", "y_m", "score"])
        for (n, ident, *_, s), (x, y) in zip(donnees, pos):
            w.writerow([int(n), int(ident), f"{x:.2f}", f"{y:.2f}", f"{s:.4f}" if s >= 0 else "-1"])
    hors = np.mean(np.isnan(pos[:, 0])) if len(pos) else 0
    print(f"{len(pos)} boîtes projetées ({hors:.2%} non projetables) -> {sortie}")

    if args.evaluer:
        chemin_gt = args.annotations or racine.parent / "data" / "SoccerTrackV2" / "mot" / f"{args.match}.txt"
        gt = lire_mot(chemin_gt)
        e, p = evaluer(calib, donnees, gt, args.pas)
        print(f"Écart en mètres (pieds de nos boîtes contre pieds annotés, {len(e)} joueurs appariés) :")
        print(f"  moyenne {e.mean():.2f} m, médiane {np.median(e):.2f} m, 90 % sous {np.percentile(e, 90):.2f} m, "
              f"max {e.max():.2f} m")
        # y = 0 : ligne de touche opposée à la caméra (haut de l'image) ; y = 68 : côté caméra
        for nom, (lo, hi) in {"loin de la caméra (y < 23 m)": (-5, 23), "milieu (23 à 46 m)": (23, 46),
                              "près de la caméra (y > 46 m)": (46, 73)}.items():
            s = (p[:, 1] >= lo) & (p[:, 1] < hi)
            if s.any():
                print(f"  {nom:30s} moyenne {e[s].mean():.2f} m, médiane {np.median(e[s]):.2f} m ({s.mean():.0%} des joueurs)")


if __name__ == "__main__":
    main()
