r"""
Étape 6 : correction souple de la calibration (spline en plaque mince), surtout pour les matchs en 3840 px.

Notre calibration (Brown k1, k2, k3, p1 + homographie, affinage conjoint) est une formule globale. Il reste
une déformation locale (raccords de l'assemblage du panorama) qu'elle ne peut pas absorber : erreurs
cohérentes par zones (champ des résidus, 18 nov.), et 1,3 à 2,0 m sur les matchs en 3840 px contre 0,75 m
ailleurs. On ajoute APRÈS la calibration une correction lisse, en mètres sur le terrain :

    pixel ──> Brown + homographie ──> position estimée (m) ──> + correction souple ──> position finale (m)

La correction est une spline en plaque mince (« thin plate spline ») ajustée sur les résidus des points
annotés : elle passe près de chaque résidu, avec une raideur réglée par lambda (lambda = 0 : passe exactement
par les points ; lambda grand : presque un simple décalage affine). La référence de SoccerTrack v2 utilise
aussi une spline en plaque mince.

Évaluation honnête, comme toujours : un point laissé de côté (toute la calibration ET la spline refaites sans
lui). Choix de lambda sur les matchs d'entraînement et de validation SEULEMENT (le test reste verrouillé :
sa calibration utilisera le lambda choisi, sans regarder son erreur).

Utilisation (depuis le dossier qui contient le dépôt et data/, plusieurs minutes) :
    python frugal-game-state-reconstruction\scripts\calibration_souple.py
    python frugal-game-state-reconstruction\scripts\calibration_souple.py --match 117092
"""

import argparse
import csv

import numpy as np

from calibration_brown import (affiner_conjoint, corriger, estimer_distorsion, estimer_homographie,
                               lignes_du_terrain, vers_terrain)
from calibration_reference import SORTIE, charger_points, taille_image

MODELE = "k1k2k3p1"
TEST = ["128057", "132831"]
SANS_TEST = ["117092", "117093", "118575", "118576", "118577", "118578", "128058", "132877"]
LAMBDAS = [0.0, 1.0, 10.0, 100.0, 1000.0]


def phi(r):
    """Noyau de la plaque mince : r² log r (0 en r = 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        v = r * r * np.log(r)
    return np.nan_to_num(v)


def tps_ajuster(X, Y, lam):
    """Spline en plaque mince X (n, 2) -> Y (n, 2) : renvoie (poids (n, 2), affine (3, 2))."""
    n = len(X)
    K = phi(np.linalg.norm(X[:, None] - X[None], axis=2)) + lam * np.eye(n)
    P = np.column_stack([np.ones(n), X])
    A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
    sol = np.linalg.solve(A, np.vstack([Y, np.zeros((3, 2))]))
    return sol[:n], sol[n:]


def tps_appliquer(Xq, X, W, a):
    return phi(np.linalg.norm(Xq[:, None] - X[None], axis=2)) @ W + np.column_stack([np.ones(len(Xq)), Xq]) @ a


def calibrer(image, terrain, taille):
    g = lignes_du_terrain(terrain, np.ones(len(terrain), bool))
    p, s = estimer_distorsion(image, g, taille, "correction", MODELE)
    H, _ = estimer_homographie(terrain, corriger(image, p, s), "tous")
    p, H = affiner_conjoint(image, terrain, p, s, H, MODELE)
    return p, s, H


def evaluer(match):
    terrain, image, _ = charger_points(match)
    taille = taille_image(match)
    erreurs = {lam: [] for lam in ["sans"] + LAMBDAS}
    for i in range(len(terrain)):
        garde = np.arange(len(terrain)) != i
        g = lignes_du_terrain(terrain, garde)
        p, s = estimer_distorsion(image, g, taille, "correction", MODELE)
        H, _ = estimer_homographie(terrain[garde], corriger(image[garde], p, s), "tous")
        p, H = affiner_conjoint(image[garde], terrain[garde], p, s, H, MODELE)
        est = vers_terrain(image, p, s, "correction", H)          # positions estimées des 65 points
        erreurs["sans"].append(np.linalg.norm(est[i] - terrain[i]))
        residus = terrain[garde] - est[garde]                       # ce que la spline doit corriger
        for lam in LAMBDAS:
            W, a = tps_ajuster(est[garde], residus, lam)
            corrige = est[i:i + 1] + tps_appliquer(est[i:i + 1], est[garde], W, a)
            erreurs[lam].append(np.linalg.norm(corrige[0] - terrain[i]))
    return {lam: np.array(e) for lam, e in erreurs.items()}


def main():
    parser = argparse.ArgumentParser(description="Correction souple de la calibration (spline en plaque mince)")
    parser.add_argument("--match", default="sans-test",
                        help='un match, ou "sans-test" (entraînement + validation, défaut)')
    args = parser.parse_args()
    if args.match in TEST:
        raise SystemExit("Le test reste verrouillé : lambda se choisit sans lui.")
    matchs = SANS_TEST if args.match == "sans-test" else [args.match]
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes = []
    print(f"{'match':7s} " + " ".join(f"{'sans' if l == 'sans' else 'λ=' + format(l, 'g'):>12s}"
                                       for l in ["sans"] + LAMBDAS) + "   (erreur moyenne / max, m)")
    for m in matchs:
        e = evaluer(m)
        print(f"{m:7s} " + " ".join(f"{v.mean():5.2f} / {v.max():4.1f}" for v in e.values()), flush=True)
        for lam, v in e.items():
            lignes.append({"match": m, "lambda": lam, "loo_moy_m": v.mean(), "loo_med_m": np.median(v),
                           "loo_max_m": v.max()})
    if len(matchs) > 1:
        print(f"{'moyenne':7s} " + " ".join(
            f"{np.mean([l['loo_moy_m'] for l in lignes if l['lambda'] == lam]):5.2f}        "
            for lam in ["sans"] + LAMBDAS))
    nom = SORTIE / ("souple_sans_test.csv" if len(matchs) > 1 else f"{args.match}_souple.csv")
    with open(nom, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print(f"\nRésultats enregistrés dans {nom}")


if __name__ == "__main__":
    main()
