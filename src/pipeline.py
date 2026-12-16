r"""Pipeline de référence complète, en une commande : d'un extrait vidéo aux positions des joueurs par équipe.

    vidéo ──> 1. détection (YOLOv8n affiné, tuiles)          results/detections/<modèle>/<match>.txt
          ──> 2. apparence (OSNet réentraîné)                results/apparences/<réseau>/<match>.npy
          ──> 3. suivi (ByteTrack + apparence, chevauchements) ┐
          ──> 4. recollage des pistes                         ├ results/pipeline/<match>/
          ──> 5. équipes, gardiens, arbitre et bord retirés   ┘
          ──> <match>_positions_finales.csv : image, id, x_m, y_m, rôle, équipe  (+ mini-carte en option)

Les étapes 1 et 2 sont longues sur le processeur du PC (environ 55 min et 1 h 45 par extrait de 4 min) :
leurs fichiers sont réutilisés s'ils existent déjà. Elles demandent chacune leur environnement :
  1. onnxruntime : dans Docker (generer.bat) si onnxruntime n'est pas installé dans ce Python ;
  2. torch + boxmot : environnement séparé ..\venv-reid (voir src/generer_apparences.py), ou Kaggle (GPU).
Les étapes 3 à 5 prennent environ 3 min par extrait.

Utilisation (console, depuis le dossier du dépôt) :
    python src/pipeline.py --match 117093
    python src/pipeline.py --match 117093 --mini-carte --evaluer     (vidéo de 30 s ; mesures si le match est annoté)
"""

import argparse
import csv
import importlib.util
import subprocess
import sys
import time
from pathlib import Path


def lancer(etape, commande, racine):
    print(f"\n=== {etape} ===\n" + " ".join(str(c) for c in commande), flush=True)
    t0 = time.time()
    subprocess.run([str(c) for c in commande], check=True, cwd=racine)
    print(f"--- {etape} : {time.time() - t0:.0f} s", flush=True)


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", required=True)
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot",
                        help="dossier contenant clips/<match>.mp4 (et <match>.txt pour --evaluer)")
    parser.add_argument("--modele", type=Path, default=racine / "models" / "yolov8n_soccertrack.onnx")
    parser.add_argument("--poids-reid", type=Path, default=racine.parent / "modeles_reid" / "osnet_x1_0_soccertrack.pt")
    parser.add_argument("--python-reid", type=Path, default=racine.parent / "venv-reid" / "Scripts" / "python.exe",
                        help="Python de l'environnement torch + boxmot (pour calculer les apparences)")
    parser.add_argument("--sortie", type=Path, default=None, help="défaut : results/pipeline/<match>")
    parser.add_argument("--mini-carte", action="store_true", help="vidéo de 30 s : image + mini-carte par équipe")
    parser.add_argument("--evaluer", action="store_true", help="HOTA et GS-HOTA (match annoté seulement)")
    args = parser.parse_args()
    m, py = args.match, sys.executable
    sortie = args.sortie or racine / "results" / "pipeline" / m
    detections = racine / "results" / "detections" / args.modele.stem / f"{m}.txt"
    apparences = racine / "results" / "apparences" / args.poids_reid.stem
    if args.modele.stem != "yolov8n_soccertrack":  # apparences propres aux détections de chaque détecteur
        apparences = apparences.with_name(f"{args.poids_reid.stem}_{args.modele.stem}")

    # 1. détection
    if detections.exists():
        print(f"1. détections déjà calculées : {detections}")
    elif importlib.util.find_spec("onnxruntime"):
        lancer("1. détection", [py, "src/generer_detections.py", "--modele", args.modele, "--st", args.st,
                                "--calibrations", "calibrations", "--matchs", m], racine)
    else:
        raise SystemExit(f"1. détections absentes ({detections}) et onnxruntime n'est pas installé ici.\n"
                         f"   Lancer d'abord, Docker Desktop ouvert : generer {args.modele.relative_to(racine)} "
                         f"--matchs {m}\n   puis relancer cette commande.")

    # 2. apparence
    if (apparences / f"{m}.npy").exists():
        print(f"2. apparences déjà calculées : {apparences / (m + '.npy')}")
    elif args.python_reid.exists():
        lancer("2. apparence (long sur processeur)", [args.python_reid, "src/generer_apparences.py",
               "--matchs", m, "--poids", args.poids_reid, "--st", args.st,
               "--detections", detections.parent, "--sortie", apparences], racine)
    else:
        raise SystemExit(f"2. apparences absentes ({apparences / (m + '.npy')}) et environnement {args.python_reid} "
                         "introuvable (voir src/generer_apparences.py, ou le notebook Kaggle).")

    # 3 à 5
    lancer("3. suivi", [py, "src/track.py", "--match", m, "--source", "fichier", "--detections", detections,
                        "--apparences", apparences, "--st", args.st, "--outdir", sortie / "suivi"], racine)
    lancer("4. recollage", [py, "src/recoller.py", "--pistes", sortie / "suivi" / "fichier_k1",
                            "--sortie", sortie / "recolle", "--matchs", m, "--st", args.st, "--sans-evaluation"], racine)
    lancer("5. équipes", [py, "src/equipes.py", "--pistes", sortie / "recolle", "--sortie", sortie / "final",
                          "--matchs", m, "--st", args.st, "--sans-evaluation"], racine)

    # fichier final : positions lissées + rôle et équipe de chaque piste
    with open(sortie / "final" / f"{m}_equipes.csv", encoding="utf-8") as f:
        roles = {int(l["id"]): (l["role"], l["equipe"]) for l in csv.DictReader(f)}
    lignes = (sortie / "final" / f"{m}_positions.csv").read_text(encoding="utf-8").splitlines()
    finales = ["image,id,x_m,y_m,role,equipe"] + [
        l + ",{},{}".format(*roles.get(int(l.split(",")[1]), ("joueur", ""))) for l in lignes[1:]]
    chemin = sortie / f"{m}_positions_finales.csv"
    chemin.write_text("\n".join(finales) + "\n", encoding="utf-8")
    print(f"\n[OK] positions finales : {chemin}")

    if args.mini_carte:
        lancer("mini-carte", [py, "src/mini_carte.py", "--match", m, "--positions", sortie / "final" / f"{m}_positions.csv",
                              "--st", args.st, "--images", "750", "--avec-video",
                              "--sortie", sortie / f"{m}_mini_carte"], racine)
    if args.evaluer:
        lancer("mesure (boîtes)", [py, "src/evaluer_suivi.py", "--pistes", sortie / "final", "--matchs", m,
                                   "--st", args.st], racine)
        lancer("mesure (terrain)", [py, "src/evaluer_terrain.py", "--pistes", sortie / "final", "--matchs", m,
                                    "--st", args.st], racine)


if __name__ == "__main__":
    main()
