r"""
Étape 2 du travail sur la distorsion : visualiser la calibration de SoccerTrack v2.

Ce que fait le script :
  1. lit une image du clip mot/clips/<match>.mp4 ;
  2. charge les 65 points annotés (raw/<match>/<match>_keypoints.json),
     qui associent une position sur le terrain (en mètres) à un pixel de l'image ;
  3. regroupe les points alignés sur le terrain (même x ou même y) en "lignes droites
     du terrain" et mesure à quel point elles sont courbées dans l'image brute ;
  4. applique la correction officielle (modèle fisheye d'OpenCV, fichiers
     camera_intrinsics.npz et mapx/mapy) et refait la même mesure ;
  5. enregistre deux images annotées (avant / après) et un CSV des mesures.

Utilisation (depuis la racine du dossier PER) :
    python frugal-game-state-reconstruction\scripts\visualiser_calibration.py --match 117093 --image 0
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


def charger_points(match: str):
    """Renvoie (terrain, image, noms) : positions terrain en mètres (N,2), pixels (N,2)."""
    with open(DONNEES / "raw" / match / f"{match}_keypoints.json") as f:
        brut = json.load(f)
    noms = list(brut.keys())
    terrain = np.array([tuple(map(float, n.strip("()").split(","))) for n in noms])
    image = np.array(list(brut.values()), dtype=np.float64)
    return terrain, image, noms


def lire_image(match: str, numero: int) -> np.ndarray:
    video = cv2.VideoCapture(str(DONNEES / "mot" / "clips" / f"{match}.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, numero)
    ok, img = video.read()
    video.release()
    if not ok:
        raise RuntimeError(f"Impossible de lire l'image {numero} du clip {match}")
    return img


def lignes_du_terrain(terrain: np.ndarray, minimum: int = 3):
    """Groupes d'indices de points ayant le même x (ou le même y) sur le terrain.
    Ces points sont alignés dans la réalité, donc ils doivent l'être dans une image sans distorsion."""
    groupes = []
    for axe, nom_axe in ((0, "x"), (1, "y")):
        for valeur in np.unique(terrain[:, axe]):
            idx = np.where(np.isclose(terrain[:, axe], valeur))[0]
            if len(idx) >= minimum:
                groupes.append((f"{nom_axe}={valeur:g}", idx))
    return groupes


def ecart_a_la_droite(points: np.ndarray):
    """Ajuste la meilleure droite (moindres carrés orthogonaux) et renvoie
    l'écart quadratique moyen et l'écart maximal des points à cette droite, en pixels."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    normale = vt[1]                      # direction perpendiculaire à la droite
    distances = (points - centre) @ normale
    return float(np.sqrt(np.mean(distances ** 2))), float(np.max(np.abs(distances)))


def dessiner(img, pixels, groupes, titre):
    sortie = img.copy()
    for nom, idx in groupes:
        pts = pixels[idx]
        ordre = np.argsort(pts[:, 0] if np.ptp(pts[:, 0]) > np.ptp(pts[:, 1]) else pts[:, 1])
        pts = pts[ordre]
        # en jaune : la ligne passant par les points annotés (suit la courbure)
        cv2.polylines(sortie, [pts.astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 2)
        # en rouge : la corde droite entre les deux extrémités (ce que serait une ligne sans distorsion)
        cv2.line(sortie, tuple(pts[0].astype(int)), tuple(pts[-1].astype(int)), (0, 0, 255), 1)
    for p in pixels:
        cv2.circle(sortie, tuple(p.astype(int)), 6, (255, 0, 255), -1)
    cv2.putText(sortie, titre, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return sortie


def main():
    parser = argparse.ArgumentParser(description="Visualiser la calibration SoccerTrack v2")
    parser.add_argument("--match", default="117093")
    parser.add_argument("--image", type=int, default=0, help="numéro de l'image du clip")
    args = parser.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)

    terrain, pixels, _ = charger_points(args.match)
    img = lire_image(args.match, args.image)
    groupes = lignes_du_terrain(terrain)
    print(f"Image {img.shape[1]}x{img.shape[0]}, {len(pixels)} points, {len(groupes)} lignes droites du terrain")

    # Correction officielle : modèle fisheye d'OpenCV
    calib = np.load(DONNEES / "raw" / args.match / f"{args.match}_camera_intrinsics.npz", allow_pickle=True)
    K, D, Knew = calib["K"], calib["D"], calib["Knew"]
    pixels_corriges = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), K, D, P=Knew).reshape(-1, 2)
    mapx = np.load(DONNEES / "raw" / args.match / f"{args.match}_mapx.npy")
    mapy = np.load(DONNEES / "raw" / args.match / f"{args.match}_mapy.npy")
    img_corrigee = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)

    # Mesures avant / après
    lignes_csv = []
    print(f"\n{'ligne':10s} {'nb':>3s} | {'brut RMS':>9s} {'brut max':>9s} | {'corr. RMS':>9s} {'corr. max':>9s}  (pixels)")
    for nom, idx in groupes:
        rms_b, max_b = ecart_a_la_droite(pixels[idx])
        rms_c, max_c = ecart_a_la_droite(pixels_corriges[idx])
        print(f"{nom:10s} {len(idx):3d} | {rms_b:9.2f} {max_b:9.2f} | {rms_c:9.2f} {max_c:9.2f}")
        lignes_csv.append([args.match, nom, len(idx), rms_b, max_b, rms_c, max_c])

    with open(SORTIE / f"{args.match}_rectitude.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["match", "ligne", "nb_points", "brut_rms_px", "brut_max_px", "corrige_rms_px", "corrige_max_px"])
        w.writerows(lignes_csv)

    cv2.imwrite(str(SORTIE / f"{args.match}_brut.jpg"),
                dessiner(img, pixels, groupes, "Image brute : points annotes"), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(SORTIE / f"{args.match}_corrige.jpg"),
                dessiner(img_corrigee, pixels_corriges, groupes, "Apres correction officielle (fisheye)"),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nImages et CSV enregistrés dans {SORTIE}")


if __name__ == "__main__":
    main()
