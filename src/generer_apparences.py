r"""Calcule l'apparence de chaque détection (ré-identification) : étape 2 du suivi amélioré.

Pour chaque boîte du fichier de détections (src/generer_detections.py), un réseau de ré-identification
(OSNet) découpe le joueur dans l'image, le redimensionne en 256 x 128 et renvoie un vecteur de 512
nombres, normalisé (longueur 1). Deux joueurs qui se ressemblent ont des vecteurs proches : leur
produit scalaire (similarité cosinus) est proche de 1.

    image + boîte ──> découpe ──> OSNet ──> vecteur d'apparence (512 nombres)

Calcul fait UNE fois et stocké, comme les détections : on règle ensuite le suivi sans tout recalculer.
Sortie : results/apparences/<réseau>/<match>.npy, tableau (N, 512) en float16, ligne i = ligne i du
fichier de détections (même ordre) ; + config.json. Fichiers non versionnés (environ 150 Mo par match).

Réseau par défaut : OSNet x1.0 entraîné sur MSMT17 (piétons en ville), tel quel, via la bibliothèque
boxmot (poids téléchargés automatiquement). Choix du 14 déc. : test rapide avant le réentraînement
d'OSNet sur nos matchs d'entraînement.

Environnement séparé (torch, boxmot), pour ne pas toucher à celui du projet :
    cd C:\Users\camca\Documents\MAM\MAM5\PER
    python -m venv venv-reid
    venv-reid\Scripts\python -m pip install boxmot

Utilisation (console, depuis le dossier du dépôt) :
    ..\venv-reid\Scripts\python src/generer_apparences.py
Options : --matchs 117093 · --images 250 (test rapide) · --poids osnet_x0_25_msmt17.pt (plus rapide)
Un match déjà calculé est sauté (relancer reprend où on s'est arrêté, au match près).
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

VALIDATION = ["117093", "132877"]


def charger_reseau(poids, appareil="cpu"):
    from boxmot.reid.backends.pytorch_backend import PyTorchBackend
    return PyTorchBackend(weights=poids, device=torch.device(appareil), half=False)


def generer(match, reseau, args, dossier):
    sortie = dossier / f"{match}.npy"
    if sortie.exists():
        print(f"{match} : déjà calculé ({sortie}), sauté")
        return
    dets = np.loadtxt(args.detections / f"{match}.txt", delimiter=",", ndmin=2)
    images = dets[:, 0].astype(int)
    boites = np.column_stack([dets[:, 2], dets[:, 3], dets[:, 2] + dets[:, 4], dets[:, 3] + dets[:, 5]])
    n_images = int(images.max()) + 1 if args.images == 0 else min(args.images, int(images.max()) + 1)
    vecteurs = np.zeros((len(dets), reseau_dim(reseau)), dtype=np.float16)
    debut_ligne = np.searchsorted(images, np.arange(n_images + 1))  # le fichier est trié par image

    capture = cv2.VideoCapture(str(args.st / "clips" / f"{match}.mp4"))
    if not capture.isOpened():
        raise FileNotFoundError(args.st / "clips" / f"{match}.mp4")
    t0 = time.time()
    for n in range(n_images):
        ok, image = capture.read()  # image BGR, comme attendu par boxmot
        if not ok:
            break
        a, b = debut_ligne[n], debut_ligne[n + 1]
        if b > a:
            vecteurs[a:b] = reseau.get_features(boites[a:b], image).astype(np.float16)
        if n % 250 == 0 and n:
            reste = (time.time() - t0) / n * (n_images - n)
            print(f"{match} : image {n}/{n_images}, environ {reste / 60:.0f} min restantes")
    capture.release()
    en_cours = dossier / f"{match}.en_cours.npy"
    np.save(en_cours, vecteurs)
    os.replace(en_cours, sortie)  # un fichier final est forcément complet
    print(f"{match} : {len(dets)} boîtes, {n_images} images, {(time.time() - t0) / 60:.1f} min -> {sortie}")


def reseau_dim(reseau):
    test = np.zeros((300, 300, 3), dtype=np.uint8)
    return reseau.get_features(np.array([[10, 10, 60, 160]]), test).shape[-1]


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detections", type=Path, default=racine / "results" / "detections" / "yolov8n_soccertrack")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--poids", type=Path, default=racine.parent / "modeles_reid" / "osnet_x1_0_msmt17.pt",
                        help="poids du réseau (téléchargés automatiquement s'ils sont absents)")
    parser.add_argument("--matchs", nargs="+", default=VALIDATION)
    parser.add_argument("--images", type=int, default=0, help="images traitées par match (0 = toutes)")
    parser.add_argument("--threads", type=int, default=0, help="threads de calcul (0 = tous)")
    parser.add_argument("--appareil", default="cpu", help="cpu ou cuda (GPU, Kaggle)")
    parser.add_argument("--sortie", type=Path, default=None,
                        help="dossier de sortie (défaut : results/apparences/<nom des poids>)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    nom = args.poids.stem + (f"_{args.images}images" if args.images else "")
    dossier = args.sortie or racine / "results" / "apparences" / nom
    dossier.mkdir(parents=True, exist_ok=True)
    reseau = charger_reseau(args.poids, args.appareil)
    (dossier / "config.json").write_text(json.dumps({
        "poids": str(args.poids), "detections": str(args.detections), "images": args.images,
        "date": datetime.now().isoformat(timespec="seconds"), "torch": torch.__version__,
        "format": "npy (N, D) float16, ligne i = ligne i du fichier de détections"}, indent=2), encoding="utf-8")
    for m in args.matchs:
        generer(m, reseau, args, dossier)


if __name__ == "__main__":
    main()
