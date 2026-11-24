r"""Prépare le jeu de données YOLO pour l'affinage de YOLOv8n (étape 2 du pipeline).

Principe : on découpe les images des extraits SoccerTrack v2 en tuiles 640x640, placées
exactement comme à l'inférence (calibration du match, chevauchement 64, marges 40 px),
et on convertit les boîtes MOT des 22 joueurs en étiquettes YOLO pour chaque tuile.

Choix validés (23 nov.) :
  - 2 images par seconde de chaque extrait de 4 min (480 images par match) ;
  - un joueur coupé par le bord d'une tuile est gardé si au moins la moitié de sa boîte
    est dans la tuile (la boîte est alors coupée au bord), sinon il est ignoré ;
  - une seule classe : 0 = joueur (les arbitres ne sont pas annotés, donc appris comme fond) ;
  - entraînement = 6 matchs, validation = 2 matchs, test non exporté (verrouillé).

Format YOLO (un .txt par tuile, une ligne par joueur, coordonnées entre 0 et 1) :
    classe  x_centre  y_centre  largeur  hauteur
Une tuile sans joueur a un fichier vide : YOLO s'en sert comme exemple de fond.

Sortie :
    <sortie>/images/{entrainement,validation}/<match>_<image>_<x>_<y>.jpg
    <sortie>/labels/{entrainement,validation}/<match>_<image>_<x>_<y>.txt
    <sortie>/data.yaml        (fichier de configuration lu par Ultralytics)
    <sortie>/resume.csv       (nombre de tuiles et de boîtes par match)
    <sortie>/controle/        (avec --controle : une tuile annotée par match, pour vérifier)

Utilisation (console, depuis le dossier du dépôt) :
    python scripts/preparer_dataset_yolo.py --controle
Test rapide sur un match et 10 images : --matchs 117093 --max-images 10
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration import charger_calibration  # noqa: E402

JEUX = {
    "entrainement": ["117092", "118575", "118576", "118577", "118578", "128058"],
    "validation": ["117093", "132877"],
}


def etiquettes_tuile(gt, x0, y0, taille, visible_min):
    """Boîtes (x1, y1, x2, y2) en pixels de l'image -> lignes YOLO pour la tuile (x0, y0)."""
    lignes, boites = [], []
    for x1, y1, x2, y2 in gt:
        aire = (x2 - x1) * (y2 - y1)
        if aire <= 0:
            continue
        cx1, cy1 = max(x1, x0), max(y1, y0)
        cx2, cy2 = min(x2, x0 + taille), min(y2, y0 + taille)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if (cx2 - cx1) * (cy2 - cy1) / aire < visible_min:
            continue
        bx1, by1, bx2, by2 = cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0
        lignes.append(f"0 {(bx1 + bx2) / 2 / taille:.6f} {(by1 + by2) / 2 / taille:.6f} "
                      f"{(bx2 - bx1) / taille:.6f} {(by2 - by1) / taille:.6f}")
        boites.append((bx1, by1, bx2, by2))
    return lignes, boites


def traiter_match(match, jeu, args):
    calib = charger_calibration(args.calibrations, match)
    tuiles = calib.placement_tuiles(args.taille, args.chevauchement, 0.0, args.marge_haut, args.marge_bas)
    gt_brut = np.loadtxt(args.st / f"{match}.txt", delimiter=",")
    capture = cv2.VideoCapture(str(args.st / "clips" / f"{match}.mp4"))
    if not capture.isOpened():
        raise FileNotFoundError(args.st / "clips" / f"{match}.mp4")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    pas = max(int(round(fps / args.images_par_seconde)), 1)

    dossier_img = args.sortie / "images" / jeu
    dossier_lab = args.sortie / "labels" / jeu
    dossier_img.mkdir(parents=True, exist_ok=True)
    dossier_lab.mkdir(parents=True, exist_ok=True)

    nb_images = nb_tuiles = nb_vides = nb_boites = 0
    controle_fait = False
    numero = 0
    while numero < total and (args.max_images is None or nb_images < args.max_images):
        if numero % pas:
            ok = capture.grab()
            numero += 1
            if not ok:
                break
            continue
        ok, image = capture.read()
        if not ok:
            break
        g = gt_brut[gt_brut[:, 0] == numero]
        gt = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
        for x0, y0 in tuiles:
            nom = f"{match}_{numero:05d}_{x0}_{y0}"
            tuile = image[y0:y0 + args.taille, x0:x0 + args.taille]
            lignes, boites = etiquettes_tuile(gt, x0, y0, args.taille, args.visible_min)
            cv2.imwrite(str(dossier_img / f"{nom}.jpg"), tuile, [cv2.IMWRITE_JPEG_QUALITY, args.qualite_jpeg])
            (dossier_lab / f"{nom}.txt").write_text("\n".join(lignes) + ("\n" if lignes else ""))
            nb_tuiles += 1
            nb_vides += not lignes
            nb_boites += len(lignes)
            if args.controle and not controle_fait and len(lignes) >= 3:
                dessin = tuile.copy()
                for bx1, by1, bx2, by2 in boites:
                    cv2.rectangle(dessin, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 2)
                (args.sortie / "controle").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.sortie / "controle" / f"{nom}.jpg"), dessin)
                controle_fait = True
        nb_images += 1
        numero += 1
    capture.release()
    print(f"{match} ({jeu}) : {nb_images} images, {len(tuiles)} tuiles par image, "
          f"{nb_tuiles} tuiles dont {nb_vides} vides, {nb_boites} boîtes")
    return {"match": match, "jeu": jeu, "images": nb_images, "tuiles_par_image": len(tuiles),
            "tuiles": nb_tuiles, "tuiles_vides": nb_vides, "boites": nb_boites}


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot",
                        help="dossier mot/ de SoccerTrack v2 (fichiers .txt et clips/)")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--sortie", type=Path, default=racine.parent / "data" / "yolo_soccertrack")
    parser.add_argument("--matchs", nargs="+", default=None, help="limiter à certains matchs")
    parser.add_argument("--images-par-seconde", type=float, default=2.0)
    parser.add_argument("--max-images", type=int, default=None, help="pour un test rapide")
    parser.add_argument("--taille", type=int, default=640)
    parser.add_argument("--chevauchement", type=int, default=64)
    parser.add_argument("--marge-haut", type=int, default=40)
    parser.add_argument("--marge-bas", type=int, default=40)
    parser.add_argument("--visible-min", type=float, default=0.5,
                        help="part minimale de la boîte d'un joueur dans la tuile pour la garder")
    parser.add_argument("--qualite-jpeg", type=int, default=90)
    parser.add_argument("--controle", action="store_true", help="enregistre une tuile annotée par match")
    args = parser.parse_args()

    resume = []
    for jeu, matchs in JEUX.items():
        for match in matchs:
            if args.matchs and match not in args.matchs:
                continue
            resume.append(traiter_match(match, jeu, args))

    args.sortie.mkdir(parents=True, exist_ok=True)
    (args.sortie / "data.yaml").write_text(
        "# Jeu de données SoccerTrack v2 en tuiles 640 (généré par scripts/preparer_dataset_yolo.py)\n"
        "path: .\n"
        "train: images/entrainement\n"
        "val: images/validation\n"
        "names:\n"
        "  0: joueur\n")
    with open(args.sortie / "resume.csv", "w", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(resume[0].keys()))
        ecrivain.writeheader()
        ecrivain.writerows(resume)
    for jeu in JEUX:
        lignes = [r for r in resume if r["jeu"] == jeu]
        if lignes:
            print(f"Total {jeu} : {sum(r['tuiles'] for r in lignes)} tuiles, "
                  f"{sum(r['boites'] for r in lignes)} boîtes")


if __name__ == "__main__":
    main()
