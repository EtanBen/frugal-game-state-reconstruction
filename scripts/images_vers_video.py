r"""
Reconstitue une vidéo .mp4 à partir des images d'une séquence SoccerNet GSR.

Utilisation (dans PowerShell, depuis le dossier PER) :
    pip install opencv-python
    python images_vers_video.py data\SoccerNetGS\valid\NOM_DE_LA_SEQUENCE

La vidéo est créée dans le dossier "videos" (ex. videos\NOM_DE_LA_SEQUENCE.mp4).
Ajoutez --toutes pour convertir toutes les séquences d'un dossier :
    python images_vers_video.py data\SoccerNetGS\valid --toutes
"""

import argparse
import sys
from pathlib import Path

import cv2

FPS = 25  # les séquences SoccerNet sont filmées à 25 images par seconde
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def trouver_images(dossier_sequence: Path) -> list[Path]:
    """Cherche les images de la séquence (souvent dans un sous-dossier img1)."""
    images = [p for p in dossier_sequence.rglob("*") if p.suffix.lower() in EXTENSIONS]
    return sorted(images)


def convertir(dossier_sequence: Path, dossier_sortie: Path) -> None:
    images = trouver_images(dossier_sequence)
    if not images:
        print(f"[!] Aucune image trouvée dans {dossier_sequence}")
        return

    premiere = cv2.imread(str(images[0]))
    if premiere is None:
        print(f"[!] Impossible de lire {images[0]}")
        return
    hauteur, largeur = premiere.shape[:2]

    dossier_sortie.mkdir(exist_ok=True)
    chemin_video = dossier_sortie / f"{dossier_sequence.name}.mp4"
    writer = cv2.VideoWriter(
        str(chemin_video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (largeur, hauteur)
    )

    for i, chemin in enumerate(images, start=1):
        image = cv2.imread(str(chemin))
        if image is None:  # image corrompue (ex. extraction interrompue) : on la saute
            print(f"[!] Image illisible ignorée : {chemin.name}")
            continue
        writer.write(image)
        if i % 250 == 0:
            print(f"   {i}/{len(images)} images...")

    writer.release()
    duree = len(images) / FPS
    print(f"[OK] {chemin_video}  ({len(images)} images, environ {duree:.0f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Images SoccerNet -> vidéo .mp4")
    parser.add_argument("dossier", type=Path, help="dossier d'une séquence (ou de toutes avec --toutes)")
    parser.add_argument("--toutes", action="store_true", help="convertir chaque sous-dossier")
    parser.add_argument("--sortie", type=Path, default=Path("videos"), help="dossier de sortie")
    args = parser.parse_args()

    if not args.dossier.exists():
        sys.exit(f"Dossier introuvable : {args.dossier}")

    if args.toutes:
        sequences = sorted(d for d in args.dossier.iterdir() if d.is_dir())
        for sequence in sequences:
            convertir(sequence, args.sortie)
    else:
        convertir(args.dossier, args.sortie)


if __name__ == "__main__":
    main()