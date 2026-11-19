r"""
Étape 4, piste A : le modèle fisheye officiel avec plus de coefficients de distorsion.

Le modèle officiel n'estime que k1 et k2 (k3 et k4 sont bloqués à 0). On teste si libérer
k3, puis k3 et k4, réduit l'erreur de position sur le terrain. L'erreur est mesurée
en laissant chaque point de côté (leave-one-out), pour ne pas favoriser un modèle
plus souple qui "apprendrait par coeur" les 65 points.

Utilisation (depuis la racine du dossier PER) :
    python frugal-game-state-reconstruction\scripts\calibration_coefs.py --match 117093
    python frugal-game-state-reconstruction\scripts\calibration_coefs.py --match tous
"""

import argparse
import csv

import cv2
import numpy as np

from calibration_reference import (ARRET, MATCHS, SORTIE, _C, calibrer, charger_points,
                                   erreurs_reprojection, homographie, image_vers_terrain,
                                   taille_image)

BASE = _C.CALIB_RECOMPUTE_EXTRINSIC + _C.CALIB_FIX_SKEW + _C.CALIB_CHECK_COND
MODELES = {
    2: BASE + _C.CALIB_FIX_K3 + _C.CALIB_FIX_K4,   # modèle officiel : k1, k2
    3: BASE + _C.CALIB_FIX_K4,                     # k1, k2, k3
    4: BASE,                                       # k1, k2, k3, k4
}


def evaluer(match: str, nb_coefs: int):
    terrain, image, _ = charger_points(match)
    taille = taille_image(match)
    reglages = MODELES[nb_coefs]
    try:
        rms, K, D, rvec, tvec = calibrer(terrain, image, taille, reglages)
    except cv2.error:
        return None
    H = homographie(terrain, image, K, D)
    err_app = np.linalg.norm(image_vers_terrain(image, K, D, H) - terrain, axis=1)

    err_loo, echecs = [], 0
    for i in range(len(terrain)):
        garde = np.arange(len(terrain)) != i
        try:
            _, Ki, Di, _, _ = calibrer(terrain[garde], image[garde], taille, reglages)
            Hi = homographie(terrain[garde], image[garde], Ki, Di)
            err_loo.append(np.linalg.norm(image_vers_terrain(image[i:i+1], Ki, Di, Hi)[0] - terrain[i]))
        except cv2.error:
            echecs += 1
    err_loo = np.array(err_loo)
    return {"match": match, "nb_coefs": nb_coefs, "rms_px": rms,
            "k": " ".join(f"{v:+.4f}" for v in D.ravel()[:nb_coefs]),
            "app_moy_m": err_app.mean(), "app_max_m": err_app.max(),
            "loo_moy_m": err_loo.mean(), "loo_med_m": np.median(err_loo), "loo_max_m": err_loo.max(),
            "loo_echecs": echecs}


def main():
    parser = argparse.ArgumentParser(description="Piste A : plus de coefficients fisheye")
    parser.add_argument("--match", default="117093", help='un identifiant de match, ou "tous"')
    args = parser.parse_args()
    matchs = MATCHS if args.match == "tous" else [args.match]
    SORTIE.mkdir(parents=True, exist_ok=True)

    resultats = []
    print(f"{'match':7s} {'coefs':>5s} {'RMS px':>7s} | {'app. moy':>8s} | {'LOO moy':>8s} {'LOO méd':>8s} {'LOO max':>8s} (m) | coefficients")
    for m in matchs:
        for n in (2, 3, 4):
            r = evaluer(m, n)
            if r is None:
                print(f"{m:7s} {n:5d}   calibration refusée par OpenCV")
                continue
            resultats.append(r)
            print(f"{m:7s} {n:5d} {r['rms_px']:7.2f} | {r['app_moy_m']:8.2f} | {r['loo_moy_m']:8.2f} "
                  f"{r['loo_med_m']:8.2f} {r['loo_max_m']:8.2f}     | {r['k']}"
                  + (f"  ({r['loo_echecs']} échecs LOO)" if r["loo_echecs"] else ""))

    nom = "coefs_tous.csv" if args.match == "tous" else f"{args.match}_coefs.csv"
    with open(SORTIE / nom, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultats[0].keys()))
        w.writeheader()
        w.writerows(resultats)
    print(f"\nRésultats enregistrés dans {SORTIE / nom}")


if __name__ == "__main__":
    main()
