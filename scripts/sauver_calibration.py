r"""
Calcule et enregistre la calibration retenue pour chaque match (validée le 19 nov. 2026) :
modèle de Brown k1, k2, k3 + p1, centre estimé, rectitude des lignes, homographie,
puis affinage conjoint, ajusté cette fois sur LES 65 POINTS (pas de point laissé de côté :
c'est la calibration qu'on utilise, pas une évaluation).

Résultat : un fichier calibrations/<match>.json par match, lu par src/calibration.py
(qui n'a besoin que de numpy, donc tourne dans le Docker d'exécution).

Utilisation (depuis le dossier qui contient le dépôt et data/) :
    python frugal-game-state-reconstruction\scripts\sauver_calibration.py
    python frugal-game-state-reconstruction\scripts\sauver_calibration.py --match 117093
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from calibration_brown import (affiner_conjoint, corriger, estimer_distorsion,
                               estimer_homographie, lignes_du_terrain, vers_terrain)
from calibration_reference import MATCHS, charger_points, taille_image
from calibration_souple import tps_ajuster

LAMBDA = 10.0  # correction souple (spline en plaque mince), choisi le 15 déc. sans le test (calibration_souple.py)

MODELE = "k1k2k3p1"
DOSSIER = Path(__file__).resolve().parents[1] / "calibrations"


def calibrer_match(match: str) -> dict:
    terrain, image, _ = charger_points(match)
    taille = taille_image(match)
    groupes = lignes_du_terrain(terrain)
    params, s = estimer_distorsion(image, groupes, taille, "correction", MODELE)
    H, _ = estimer_homographie(terrain, corriger(image, params, s), "tous")
    params, H = affiner_conjoint(image, terrain, params, s, H, MODELE)
    G = np.linalg.inv(H)
    G = G / G[2, 2]
    est = vers_terrain(image, params, s, "correction", H)
    err = np.linalg.norm(est - terrain, axis=1)
    poids, affine = tps_ajuster(est, terrain - est, LAMBDA)
    # Signe de la 3e coordonnée homogène pour les points du terrain : un pixel qui donne
    # le signe opposé est "derrière" la caméra (ciel, tribunes) et doit être ignoré.
    corr = corriger(image, params, s)
    w = np.column_stack([corr, np.ones(len(corr))]) @ G[2]
    k1, k2, k3, p1, p2, cx, cy = (float(v) for v in params)
    return {
        "match": match,
        "date": date.today().isoformat(),
        "modele": "Brown k1 k2 k3 p1, centre estimé, rectitude + homographie + affinage conjoint, "
                  "puis correction souple (spline en plaque mince sur les résidus, en mètres)",
        "taille_image": [int(taille[0]), int(taille[1])],
        "repere_terrain": "origine au coin, x de 0 à 105 m, y de 0 à 68 m (mêmes conventions que les points annotés)",
        "distorsion": {"k1": k1, "k2": k2, "k3": k3, "p1": p1, "p2": p2, "cx": cx, "cy": cy, "s": float(s)},
        "G_image_corrigee_vers_terrain": G.tolist(),
        "signe_w_terrain": int(np.sign(np.median(w))),
        "erreur_points_annotes_m": {"moyenne": float(err.mean()), "max": float(err.max())},
        "correction_souple": {"lambda": LAMBDA, "centres": est.tolist(), "poids": poids.tolist(),
                              "affine": affine.tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description="Enregistre la calibration retenue de chaque match")
    parser.add_argument("--match", default="tous", help='un identifiant de match, ou "tous"')
    args = parser.parse_args()
    matchs = MATCHS if args.match == "tous" else [args.match]
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for m in matchs:
        calib = calibrer_match(m)
        with open(DOSSIER / f"{m}.json", "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=2, ensure_ascii=False)
        e = calib["erreur_points_annotes_m"]
        print(f"{m} : erreur sur les points annotés {e['moyenne']:.2f} m (max {e['max']:.2f} m) -> {DOSSIER / (m + '.json')}")


if __name__ == "__main__":
    main()
