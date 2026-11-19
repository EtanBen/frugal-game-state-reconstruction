r"""
Étape 3 du travail sur la distorsion : refaire nous-mêmes la calibration officielle de SoccerTrack v2.

On repart des 65 points annotés et on lance le même calcul que les auteurs
(cv2.fisheye.calibrate, mêmes réglages). On vérifie qu'on retrouve leur erreur RMS et
leurs paramètres K et D, puis on mesure l'erreur de position sur le terrain, en mètres :
  - "sur les points d'apprentissage" : on calibre avec les 65 points et on mesure l'erreur
    sur ces mêmes 65 points (optimiste, car le modèle les a déjà vus) ;
  - "en laissant un point de côté" (leave-one-out) : pour chaque point, on calibre avec
    les 64 autres puis on mesure l'erreur sur le point mis de côté (plus honnête).

Utilisation (depuis la racine du dossier PER) :
    python frugal-game-state-reconstruction\scripts\calibration_reference.py --match 117093
    python frugal-game-state-reconstruction\scripts\calibration_reference.py --match tous
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[2]          # dossier qui contient le dépôt et data/
DONNEES = RACINE / "data" / "SoccerTrackV2"
SORTIE = Path(__file__).resolve().parents[1] / "results" / "calibration"   # dossier results du dépôt
MATCHS = ["117092", "117093", "118575", "118576", "118577",
          "118578", "128057", "128058", "132831", "132877"]

# Mêmes réglages que le code officiel (src/calibration/generate_calibration_mappings.py).
# OpenCV 4 range ces constantes dans cv2.fisheye, OpenCV 5 dans cv2 : on prend celles qui existent.
_C = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_K3") else cv2
REGLAGES = (
    _C.CALIB_RECOMPUTE_EXTRINSIC   # recalcule la position de la caméra à chaque itération
    + _C.CALIB_FIX_SKEW            # pixels rectangulaires (pas de cisaillement)
    + _C.CALIB_CHECK_COND          # refuse un calcul mal conditionné (données incohérentes)
    + _C.CALIB_FIX_K3              # on n'estime que k1 et k2
    + _C.CALIB_FIX_K4
)
ARRET = (cv2.TermCriteria_COUNT + cv2.TermCriteria_EPS, 100, 1e-6)  # 100 itérations max ou progrès < 1e-6


def charger_points(match: str):
    with open(DONNEES / "raw" / match / f"{match}_keypoints.json") as f:
        brut = json.load(f)
    noms = list(brut.keys())
    terrain = np.array([tuple(map(float, n.strip("()").split(","))) for n in noms])
    image = np.array(list(brut.values()), dtype=np.float64)
    return terrain, image, noms


def taille_image(match: str):
    video = cv2.VideoCapture(str(DONNEES / "mot" / "clips" / f"{match}.mp4"))
    largeur = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    return largeur, hauteur


def calibrer(terrain, image, taille, reglages=REGLAGES):
    """Calibration fisheye sur une seule vue d'un plan (le terrain, à hauteur z = 0)."""
    objet = np.hstack([terrain, np.zeros((len(terrain), 1))]).astype(np.float64).reshape(-1, 1, 3)
    pixels = image.astype(np.float64).reshape(-1, 1, 2)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        [objet], [pixels], taille, np.zeros((3, 3)), np.zeros((4, 1)),
        flags=reglages, criteria=ARRET)
    return rms, K, D, rvecs[0], tvecs[0]


def erreurs_reprojection(terrain, image, K, D, rvec, tvec):
    """Distance en pixels entre chaque point cliqué et l'endroit où le modèle le replace."""
    objet = np.hstack([terrain, np.zeros((len(terrain), 1))]).reshape(-1, 1, 3)
    projetes, _ = cv2.fisheye.projectPoints(objet, rvec, tvec, K, D)
    return np.linalg.norm(projetes.reshape(-1, 2) - image, axis=1)


def image_vers_terrain(pixels, K, D, H):
    """Pixel brut -> on retire la distorsion -> homographie -> position terrain (mètres)."""
    normalises = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), K, D)   # coordonnées sans distorsion
    return cv2.perspectiveTransform(normalises, H).reshape(-1, 2)


def homographie(terrain, image, K, D):
    normalises = cv2.fisheye.undistortPoints(image.reshape(-1, 1, 2), K, D)
    H, _ = cv2.findHomography(normalises, terrain.reshape(-1, 1, 2), 0)        # DLT sur tous les points
    return H


def etudier(match: str):
    terrain, image, noms = charger_points(match)
    taille = taille_image(match)
    print(f"\n=== Match {match} : image {taille[0]}x{taille[1]}, {len(noms)} points ===")
    try:
        rms, K, D, rvec, tvec = calibrer(terrain, image, taille)
    except cv2.error as e:
        print(f"  ÉCHEC de la calibration (OpenCV refuse le calcul) : {str(e).splitlines()[-1][:120]}")
        return None

    officiel = np.load(DONNEES / "raw" / match / f"{match}_camera_intrinsics.npz", allow_pickle=True)
    print(f"  RMS : nous {rms:.2f} px | officiel {float(officiel['rms']):.2f} px")
    print(f"  fx, fy : nous {K[0,0]:.1f}, {K[1,1]:.1f} | officiel {officiel['K'][0,0]:.1f}, {officiel['K'][1,1]:.1f}")
    print(f"  cx, cy : nous {K[0,2]:.1f}, {K[1,2]:.1f} | officiel {officiel['K'][0,2]:.1f}, {officiel['K'][1,2]:.1f}")
    print(f"  k1, k2 : nous {D[0,0]:+.4f}, {D[1,0]:+.4f} | officiel {officiel['D'][0,0]:+.4f}, {officiel['D'][1,0]:+.4f}")

    err_px = erreurs_reprojection(terrain, image, K, D, rvec, tvec)
    pires = np.argsort(err_px)[::-1][:3]
    print(f"  Reprojection (px) : médiane {np.median(err_px):.1f}, max {err_px.max():.1f}  "
          f"| pires points : " + ", ".join(f"{noms[i]} {err_px[i]:.1f}" for i in pires))

    # Erreur en mètres sur les points d'apprentissage
    H = homographie(terrain, image, K, D)
    err_m = np.linalg.norm(image_vers_terrain(image, K, D, H) - terrain, axis=1)

    # Erreur en mètres en laissant chaque point de côté
    err_loo = []
    for i in range(len(terrain)):
        garde = np.arange(len(terrain)) != i
        try:
            _, Ki, Di, _, _ = calibrer(terrain[garde], image[garde], taille)
            Hi = homographie(terrain[garde], image[garde], Ki, Di)
            err_loo.append(np.linalg.norm(image_vers_terrain(image[i:i+1], Ki, Di, Hi)[0] - terrain[i]))
        except cv2.error:
            err_loo.append(np.nan)
    err_loo = np.array(err_loo)
    print(f"  Erreur terrain (m), points d'apprentissage : moyenne {err_m.mean():.2f}, max {err_m.max():.2f}")
    print(f"  Erreur terrain (m), un point laissé de côté : moyenne {np.nanmean(err_loo):.2f}, "
          f"max {np.nanmax(err_loo):.2f}")

    return [match, f"{taille[0]}x{taille[1]}", rms, float(officiel["rms"]),
            K[0, 0], K[1, 1], K[0, 2], K[1, 2], D[0, 0], D[1, 0],
            float(np.median(err_px)), float(err_px.max()),
            float(err_m.mean()), float(err_m.max()), float(np.nanmean(err_loo)), float(np.nanmax(err_loo))]


def main():
    parser = argparse.ArgumentParser(description="Refaire la calibration officielle SoccerTrack v2")
    parser.add_argument("--match", default="117093", help='un identifiant de match, ou "tous"')
    args = parser.parse_args()
    matchs = MATCHS if args.match == "tous" else [args.match]
    SORTIE.mkdir(parents=True, exist_ok=True)

    lignes = [l for l in (etudier(m) for m in matchs) if l is not None]
    nom = "reference_tous.csv" if args.match == "tous" else f"{args.match}_reference.csv"
    with open(SORTIE / nom, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["match", "taille", "rms_px", "rms_officiel_px", "fx", "fy", "cx", "cy", "k1", "k2",
                    "reproj_med_px", "reproj_max_px", "terrain_moy_m", "terrain_max_m",
                    "loo_moy_m", "loo_max_m"])
        w.writerows(lignes)
    print(f"\nRésultats enregistrés dans {SORTIE / nom}")


if __name__ == "__main__":
    main()
