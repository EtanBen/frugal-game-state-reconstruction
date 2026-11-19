r"""
Explore et télécharge PARTIELLEMENT SoccerTrack v2 (145 Go au total, ne pas tout prendre).

Prérequis (une seule fois, dans PowerShell) :
    pip install -U huggingface_hub
    hf auth login        (ou : huggingface-cli login)   -> coller un token "Read"
    + accepter les conditions sur https://huggingface.co/datasets/atomscott/soccertrack-v2

1) Lister les dossiers et leur taille, sans rien télécharger :
    python frugal-game-state-reconstruction\scripts\soccertrack_v2.py --lister
   Détail d'un dossier :
    python frugal-game-state-reconstruction\scripts\soccertrack_v2.py --lister --dossier mot

2) Télécharger seulement certains fichiers (motifs) :
    python frugal-game-state-reconstruction\scripts\soccertrack_v2.py --telecharger "mot/*"
   Les fichiers arrivent dans data\SoccerTrackV2
"""

import argparse
from collections import defaultdict

from huggingface_hub import HfApi, snapshot_download

REPO = "atomscott/soccertrack-v2"
DESTINATION = "data/SoccerTrackV2"


def lister(dossier: str | None) -> None:
    api = HfApi()
    fichiers = api.list_repo_tree(REPO, repo_type="dataset", recursive=True,
                                  path_in_repo=dossier)
    tailles = defaultdict(int)
    nombres = defaultdict(int)
    detail = []
    for f in fichiers:
        taille = getattr(f, "size", None)
        if taille is None:  # c'est un dossier
            continue
        chemin = f.path
        if dossier:
            detail.append((chemin, taille))
            cle = "/".join(chemin.split("/")[:2])
        else:
            cle = chemin.split("/")[0]
        tailles[cle] += taille
        nombres[cle] += 1

    print(f"{'dossier':40s} {'fichiers':>8s} {'taille':>10s}")
    for cle in sorted(tailles):
        print(f"{cle:40s} {nombres[cle]:8d} {tailles[cle] / 1e9:8.2f} Go")
    print(f"{'TOTAL':40s} {sum(nombres.values()):8d} {sum(tailles.values()) / 1e9:8.2f} Go")

    if dossier and len(detail) <= 60:
        print("\nDétail :")
        for chemin, taille in sorted(detail):
            print(f"  {taille / 1e6:10.1f} Mo  {chemin}")


def telecharger(motifs: list[str]) -> None:
    chemin = snapshot_download(REPO, repo_type="dataset", local_dir=DESTINATION,
                               allow_patterns=motifs)
    print(f"[OK] fichiers téléchargés dans {chemin}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SoccerTrack v2 : exploration et téléchargement partiel")
    parser.add_argument("--lister", action="store_true", help="affiche les tailles sans télécharger")
    parser.add_argument("--dossier", default=None, help="avec --lister : détaille ce dossier")
    parser.add_argument("--telecharger", nargs="+", metavar="MOTIF", help='ex. "mot/*"')
    args = parser.parse_args()

    if args.telecharger:
        telecharger(args.telecharger)
    else:
        lister(args.dossier)


if __name__ == "__main__":
    main()
