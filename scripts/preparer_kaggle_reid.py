r"""Prépare le zip à envoyer sur Kaggle pour le réentraînement d'OSNet (étape 2b du suivi).

Contenu (zip sans compression : les vidéos mp4 sont déjà compressées) :
    mot/<match>.txt           annotations (boîtes + identités) des 6 matchs d'entraînement et des 2 de validation
    mot/clips/<match>.mp4     extraits de 4 min de ces 8 matchs
    detections/<match>.txt    nos détections de la validation (pour y recalculer les apparences sur GPU)
    poids/osnet_x1_0_msmt17.pt  OSNet pré-entraîné (point de départ du réentraînement)
    code/*.py                 le dossier src/ du dépôt (generer_apparences.py et ses voisins)

Le TEST (128057, 132831) n'est pas envoyé : il reste verrouillé jusqu'à la fin du projet.
Environ 2,8 Go. Sur Kaggle : jeu de données PRIVÉ « soccertrack-reid ».

Utilisation (console, depuis le dossier du dépôt) :
    python scripts/preparer_kaggle_reid.py
Sortie : PER/kaggle_reid.zip
"""

import zipfile
from pathlib import Path

ENTRAINEMENT = ["117092", "118575", "118576", "118577", "118578", "128058"]
VALIDATION = ["117093", "132877"]


def main():
    depot = Path(__file__).resolve().parents[1]
    per = depot.parent
    mot = per / "data" / "SoccerTrackV2" / "mot"
    fichiers = []
    for m in ENTRAINEMENT + VALIDATION:
        fichiers += [(mot / f"{m}.txt", f"mot/{m}.txt"), (mot / "clips" / f"{m}.mp4", f"mot/clips/{m}.mp4")]
    for m in VALIDATION:
        fichiers.append((depot / "results" / "detections" / "yolov8n_soccertrack" / f"{m}.txt", f"detections/{m}.txt"))
    fichiers.append((per / "modeles_reid" / "osnet_x1_0_msmt17.pt", "poids/osnet_x1_0_msmt17.pt"))
    fichiers += [(f, f"code/{f.name}") for f in sorted((depot / "src").glob("*.py"))]

    manquants = [str(f) for f, _ in fichiers if not f.exists()]
    if manquants:
        raise SystemExit("Fichiers introuvables :\n  " + "\n  ".join(manquants))
    total = sum(f.stat().st_size for f, _ in fichiers)
    print(f"{len(fichiers)} fichiers, {total / 1e9:.2f} Go")
    sortie = per / "kaggle_reid.zip"
    with zipfile.ZipFile(sortie, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f, nom in fichiers:
            print(f"  {nom}")
            z.write(f, nom)
    print(f"[OK] {sortie} ({sortie.stat().st_size / 1e9:.2f} Go)")


if __name__ == "__main__":
    main()
