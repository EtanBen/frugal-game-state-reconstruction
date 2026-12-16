r"""Évaluation du suivi : HOTA (et DetA, AssA, LocA, MOTA, IDF1, IDSW) avec TrackEval.

TrackEval est la bibliothèque officielle des auteurs de HOTA, utilisée par les articles :
    pip install git+https://github.com/JonathonLuiten/TrackEval.git

    HOTA = racine( DetA x AssA )
      DetA : les joueurs sont-ils trouvés ?          (qualité de la détection)
      AssA : chaque joueur garde-t-il son numéro ?   (qualité du suivi)
    moyennés sur les seuils d'IoU de 0,05 à 0,95.

Ce script :
  1. lit nos pistes (src/track.py, format MOT, images à partir de 0) et les annotations SoccerTrack ;
  2. les recopie au format MOTChallenge attendu par TrackEval, dans un dossier temporaire
     (images à partir de 1, colonne « à garder » = 1, classe = 1) : nos fichiers ne sont pas modifiés ;
  3. lance TrackEval et affiche les mesures par match et sur l'ensemble ;
  4. ajoute les résultats à results/evaluation_suivi.csv, avec la configuration du suivi
     (<match>_config.json écrit par track.py). Si le suivi n'a traité que le début de l'extrait
     (--images), seules ces images sont évaluées.

Limite : les arbitres ne sont pas annotés ; leurs pistes comptent comme des erreurs (HOTA un peu sous-estimé).

Utilisation (console, depuis le dossier du dépôt) :
    python src/evaluer_suivi.py --pistes results/suivi/fichier_k1
    python src/evaluer_suivi.py --pistes results/suivi/gt_k1        (test : doit donner presque 100 %)
Options : --jeu validation (défaut) · --matchs 117093
"""

import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from detection import JEUX, commit_git, matchs_du_jeu


def importer_trackeval():
    """TrackEval utilise des alias retirés de numpy 2 (np.float, np.int, np.bool) : on les remet
    avant l'import, sans changer la version de numpy du projet."""
    for nom, typ in (("float", float), ("int", int), ("bool", bool)):
        if nom not in np.__dict__:
            setattr(np, nom, typ)
    try:
        import trackeval
    except ImportError:
        raise SystemExit("TrackEval n'est pas installé :\n"
                         "    pip install git+https://github.com/JonathonLuiten/TrackEval.git")
    return trackeval


def ecrire_mot(source, destination, est_gt, n_max=None):
    """Fichier MOT (images à partir de 0) -> fichier MOTChallenge (images à partir de 1).
    n_max : ne garder que les images 0 à n_max - 1 (quand le suivi n'a traité que le début de l'extrait)."""
    d = np.loadtxt(source, delimiter=",", ndmin=2)
    if n_max:
        d = d[d[:, 0] < n_max]
    lignes = []
    for ligne in d:
        n, ident, x, y, w, h = ligne[:6]
        if est_gt:   # à garder = 1, classe = 1 (piéton), visibilité = 1
            lignes.append(f"{int(n) + 1},{int(ident)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1")
        else:        # confiance = 1, x/y/z inutilisés
            lignes.append(f"{int(n) + 1},{int(ident)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return int(d[:, 0].max()) + 1, len(np.unique(d[:, 1]))


def evaluer(pistes, matchs, st):
    """HOTA, CLEAR et Identity (TrackEval) des pistes de track.py sur les matchs donnés.
    Renvoie une liste de dictionnaires, un par match, plus « ensemble » s'il y a plusieurs matchs."""
    trackeval = importer_trackeval()
    matchs = [m for m in matchs if (pistes / f"{m}.txt").exists()]
    if not matchs:
        raise SystemExit(f"Aucun fichier de pistes <match>.txt dans {pistes}")
    configs = {}
    for m in matchs:  # réglages du suivi écrits par track.py, un fichier par match
        chemin = pistes / f"{m}_config.json"
        configs[m] = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}

    tmp = Path(tempfile.mkdtemp(prefix="evaluer_suivi_"))
    try:
        dossier_gt, dossier_trk = tmp / "gt", tmp / "trackers"
        longueurs, nb_ids = {}, {}
        for m in matchs:
            n_max = configs[m].get("images_traitees")
            n_gt, _ = ecrire_mot(st / f"{m}.txt", dossier_gt / m / "gt" / "gt.txt", est_gt=True, n_max=n_max)
            (dossier_gt / m / "seqinfo.ini").write_text(
                f"[Sequence]\nname={m}\nseqLength={n_gt}\nframeRate=25\nimWidth=4096\nimHeight=1080\n",
                encoding="utf-8")
            _, nb_ids[m] = ecrire_mot(pistes / f"{m}.txt", dossier_trk / "nous" / "data" / f"{m}.txt",
                                      est_gt=False)
            longueurs[m] = n_gt

        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                            "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                            "PLOT_CURVES": False, "DISPLAY_LESS_PROGRESS": True, "PRINT_ONLY_COMBINED": True})
        dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dataset_config.update({"GT_FOLDER": str(dossier_gt), "TRACKERS_FOLDER": str(dossier_trk),
                               "TRACKERS_TO_EVAL": ["nous"], "TRACKER_SUB_FOLDER": "data",
                               "OUTPUT_FOLDER": str(tmp / "sortie"), "BENCHMARK": "SoccerTrack",
                               "SPLIT_TO_EVAL": "val", "SKIP_SPLIT_FOL": True, "SEQ_INFO": longueurs,
                               "DO_PREPROC": False, "CLASSES_TO_EVAL": ["pedestrian"], "PRINT_CONFIG": False})
        evaluateur = trackeval.Evaluator(eval_config)
        jeu_donnees = trackeval.datasets.MotChallenge2DBox(dataset_config)
        sans_config = {"PRINT_CONFIG": False}
        mesures = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(sans_config), trackeval.metrics.Identity(sans_config)]
        resultats, _ = evaluateur.evaluate([jeu_donnees], mesures)
        res = resultats["MotChallenge2DBox"]["nous"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    date, commit = datetime.now().isoformat(timespec="seconds"), commit_git(Path(__file__).resolve().parents[1])
    lignes = []
    for nom in matchs + (["COMBINED_SEQ"] if len(matchs) > 1 else []):
        r = res[nom]["pedestrian"]
        h, c, i = r["HOTA"], r["CLEAR"], r["Identity"]
        ligne = {"date": date, "pistes": str(pistes.name), "match": nom if nom != "COMBINED_SEQ" else "ensemble",
                 "HOTA": round(float(np.mean(h["HOTA"])), 4), "DetA": round(float(np.mean(h["DetA"])), 4),
                 "AssA": round(float(np.mean(h["AssA"])), 4), "LocA": round(float(np.mean(h["LocA"])), 4),
                 "DetRe": round(float(np.mean(h["DetRe"])), 4), "DetPr": round(float(np.mean(h["DetPr"])), 4),
                 "DetA_IoU50": round(float(h["DetA"][9]), 4), "DetA_IoU80": round(float(h["DetA"][15]), 4),
                 "MOTA": round(float(c["MOTA"]), 4), "IDF1": round(float(i["IDF1"]), 4), "IDSW": int(c["IDSW"]),
                 "identifiants": nb_ids.get(nom, sum(nb_ids.values())),
                 "images": sum(longueurs.values()) if nom == "COMBINED_SEQ" else longueurs[nom]}
        cfg = configs[matchs[0]] if nom == "COMBINED_SEQ" else configs[nom]
        ligne.update({"source": cfg.get("source", ""), "k": cfg.get("k", ""), "memoire_s": cfg.get("memoire", ""),
                      "expansion": cfg.get("expansion", ""), "detections": Path(cfg.get("detections") or "").parent.name,
                      "commit": cfg.get("commit", commit)})
        lignes.append(ligne)
    return lignes


def ajouter_csv(chemin, lignes):
    """Ajoute des lignes à un CSV ; le réécrit si de nouvelles colonnes sont apparues."""
    anciennes, colonnes = [], list(lignes[0])
    if chemin.exists():
        with chemin.open(newline="", encoding="utf-8") as f:
            lecteur = csv.DictReader(f)
            anciennes = list(lecteur)
            colonnes = list(lecteur.fieldnames or []) + [c for c in colonnes if c not in (lecteur.fieldnames or [])]
    with chemin.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=colonnes, restval="")
        w.writeheader()
        w.writerows(anciennes + lignes)


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pistes", type=Path, required=True, help="dossier de sortie de track.py (<match>.txt)")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot",
                        help="dossier mot/ de SoccerTrack v2 (annotations <match>.txt)")
    parser.add_argument("--jeu", choices=list(JEUX) + ["tous"], default="validation")
    parser.add_argument("--matchs", nargs="+", help="remplace --jeu par une liste de matchs")
    parser.add_argument("--sortie", type=Path, default=racine / "results" / "evaluation_suivi.csv")
    args = parser.parse_args()

    lignes = evaluer(args.pistes, args.matchs or matchs_du_jeu(args.jeu), args.st)
    print(f"\nPistes : {args.pistes}")
    print(f"{'match':16s} {'HOTA':>6s} {'DetA':>6s} {'AssA':>6s} {'LocA':>6s} {'MOTA':>6s} {'IDF1':>6s} "
          f"{'IDSW':>5s} {'identifiants':>12s} | {'DetRe':>6s} {'DetPr':>6s} {'DetA50':>6s} {'DetA80':>6s}")
    for ligne in lignes:
        print(f"{ligne['match']:16s} {ligne['HOTA']:6.1%} {ligne['DetA']:6.1%} {ligne['AssA']:6.1%} "
              f"{ligne['LocA']:6.1%} {ligne['MOTA']:6.1%} {ligne['IDF1']:6.1%} {ligne['IDSW']:5d} "
              f"{ligne['identifiants']:12d} | {ligne['DetRe']:6.1%} {ligne['DetPr']:6.1%} {ligne['DetA_IoU50']:6.1%} "
              f"{ligne['DetA_IoU80']:6.1%}")
    ajouter_csv(args.sortie, lignes)
    print(f"Résultats ajoutés dans {args.sortie}")


if __name__ == "__main__":
    main()
