r"""Génère les fichiers de détections pour le suivi : un fichier par match, toutes les images.

Même détection que partout ailleurs (src/detection.py : tuiles calibrées, réseau, fusion, filtre
hors terrain), sur les 25 images par seconde de l'extrait, au seuil bas de ByteTrack (0,1) :
le suivi utilise aussi les boîtes peu sûres (score entre 0,1 et 0,5).

Format (une ligne par boîte, comme les annotations MOT) :
    image, -1, x, y, w, h, score, -1, -1, -1
    image numérotée à partir de 0 ; x, y = coin haut gauche ; pixels de l'image complète.
Lecture côté suivi : from detection import lire_detections.
Avec --k dans le suivi, il suffit d'ignorer les images qui ne sont pas multiples de k.

Sortie : results/detections/<modèle>/<match>.txt + config.json (modèle, seuils, commit, date).
Environ 55 min par match sur le Ryzen 5 5500U (6 000 images, 7 tuiles).

Utilisation (Docker, console cmd, depuis le dossier du dépôt, sur une seule ligne) :
    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/generer_detections.py --modele models/yolov8n_soccertrack.onnx
Options : --jeu validation (défaut) · --matchs 117093 · --images 250 (test rapide) · --ecraser
Un match déjà généré est sauté (relancer reprend où on s'est arrêté, au match près).
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from calibration import charger_calibration
from detection import DetecteurTerrain, commit_git, lignes_mot, matchs_du_jeu


def generer(match, args, dossier):
    sortie = dossier / f"{match}.txt"
    if sortie.exists() and not args.ecraser:
        print(f"{match} : déjà généré ({sortie}), sauté")
        return
    calib = charger_calibration(args.calibrations, match)
    det = DetecteurTerrain(args.modele, calib, args.threads, args.chevauchement, args.marge_tuiles,
                           args.marge_haut, args.marge_bas, args.marge_terrain, args.iou_nms,
                           fusion_ios=args.fusion_ios)
    capture = cv2.VideoCapture(str(args.st / "clips" / f"{match}.mp4"))
    if not capture.isOpened():
        raise FileNotFoundError(args.st / "clips" / f"{match}.mp4")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.images:
        total = min(total, args.images)
    provisoire = sortie.with_suffix(".en_cours")
    debut, nb_boites = time.perf_counter(), 0
    with provisoire.open("w", encoding="utf-8") as f:
        for n in range(total):
            ok, image = capture.read()
            if not ok:
                break
            boites, scores = det.detecter(image, args.conf)
            lignes = lignes_mot(n, boites, scores)
            if lignes:
                f.write("\n".join(lignes) + "\n")
            nb_boites += len(lignes)
            if (n + 1) % 500 == 0:
                ecoule = time.perf_counter() - debut
                reste = ecoule / (n + 1) * (total - n - 1)
                print(f"{match} : {n + 1}/{total} images, {nb_boites / (n + 1):.1f} boîtes par image, "
                      f"encore environ {reste / 60:.0f} min")
    capture.release()
    provisoire.replace(sortie)  # le fichier final n'existe que si le match est allé au bout
    duree = time.perf_counter() - debut
    print(f"{match} : terminé, {n + 1} images, {nb_boites} boîtes, {duree / 60:.1f} min -> {sortie}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--st", type=Path, default=Path("/app/st"), help="dossier mot/ de SoccerTrack v2")
    parser.add_argument("--calibrations", type=Path, default=Path("calibrations"))
    parser.add_argument("--modele", type=Path, default=Path("models/yolov8n_soccertrack.onnx"))
    parser.add_argument("--jeu", choices=["entrainement", "validation", "test", "tous"], default="validation")
    parser.add_argument("--matchs", nargs="+", help="remplace --jeu par une liste de matchs")
    parser.add_argument("--conf", type=float, default=0.1, help="seuil bas de ByteTrack")
    parser.add_argument("--iou-nms", type=float, default=0.45)
    parser.add_argument("--commit", default=None,
                        help="commit du code mesuré (donné par mesurer.bat / generer.bat, avec +modifs si le code "
                             "n'est pas commité) ; par défaut lu dans .git, sans voir les modifications")
    parser.add_argument("--fusion-ios", type=float, default=0.7,
                        help="jonctions des tuiles : seuil d'IoS (0 = désactivé, comme avant le 24 nov.)")
    parser.add_argument("--chevauchement", type=int, default=64)
    parser.add_argument("--marge-tuiles", type=float, default=0.0)
    parser.add_argument("--marge-haut", type=int, default=40)
    parser.add_argument("--marge-bas", type=int, default=40)
    parser.add_argument("--marge-terrain", type=float, default=3.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--images", type=int, default=0, help="limiter le nombre d'images (test rapide)")
    parser.add_argument("--sortie", type=Path, default=Path("results/detections"))
    parser.add_argument("--ecraser", action="store_true", help="refaire les matchs déjà générés")
    args = parser.parse_args()

    dossier = args.sortie / args.modele.stem
    dossier.mkdir(parents=True, exist_ok=True)
    matchs = args.matchs or matchs_du_jeu(args.jeu)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"matchs": matchs, "commit": args.commit or commit_git("."),
                   "date": datetime.now().isoformat(timespec="seconds"),
                   "format": "image,-1,x,y,w,h,score,-1,-1,-1 ; image à partir de 0 ; pixels de l'image complète"})
    (dossier / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    for m in matchs:
        generer(m, args, dossier)


if __name__ == "__main__":
    main()
