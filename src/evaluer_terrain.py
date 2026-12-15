r"""Évaluation sur le terrain : GS-HOTA sans attributs (positions en mètres + identités).

GS-HOTA est la mesure officielle de la reconstruction de l'état de jeu (SoccerNet-GSR, reprise par
SoccerTrack v2). C'est un HOTA calculé sur le terrain, en mètres, au lieu des boîtes dans l'image.
La ressemblance entre un joueur annoté et une piste est une gaussienne de leur distance d :

    sim(d) = exp( ln(0,05) x d² / tau² ),   tau = 5 m        (sim = 1 à 0 m, 0,05 à 5 m)

HOTA est ensuite moyenné sur les seuils de ressemblance 0,05 à 0,95, soit des distances de 5 m à 0,65 m.
« Sans attributs » : on ne demande ni le rôle, ni l'équipe, ni le numéro de maillot (on ne les lit pas).

    HOTA = racine( DetA x AssA )
      DetA : les joueurs sont-ils trouvés, au bon endroit sur le terrain ?
      AssA : chaque joueur garde-t-il son numéro ?
      LocA : précision de la position des joueurs trouvés (1 = position exacte)

Vérité terrain (choix du 13 déc.) : les boîtes annotées de mot/<match>.txt, pieds (milieu du bas)
projetés avec notre calibration (src/projection.py). Les positions officielles du dossier gsr/ ne sont
pas utilisées : 2,7 Go par mi-temps, et leur origine n'est pas documentée (si ce sont les positions du
fournisseur, elles s'écartent d'environ 3,5 m des nôtres, voir journal du 24 nov.).
Conséquence : l'erreur de la calibration elle-même (environ 0,75 m) n'est pas comptée ; seules le sont
les erreurs de la détection, du suivi et du lissage. Les arbitres ne sont pas annotés : leurs pistes
comptent comme des erreurs, comme dans evaluer_suivi.py.

Le calcul de HOTA est celui de TrackEval (trackeval.metrics.HOTA), avec nos ressemblances en mètres.

Utilisation (console, depuis le dossier du dépôt) :
    python src/evaluer_terrain.py --pistes results/suivi/fichier_k1                (positions lissées)
    python src/evaluer_terrain.py --pistes results/suivi/fichier_k1 --brutes       (sans lissage)
    python src/evaluer_terrain.py --verif           (annotations contre elles-mêmes : doit donner 100 %)
Options : --jeu validation (défaut) · --matchs 117093 · --tau 5
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from calibration import charger_calibration
from detection import JEUX, commit_git, matchs_du_jeu
from evaluer_suivi import ajouter_csv, importer_trackeval
from projection import lire_mot, projeter


def positions_annotees(chemin_mot, calib, n_max=None):
    """Annotations MOT -> tableau (N, 4) : image, id, x_m, y_m (pieds projetés, points non projetables retirés)."""
    d = lire_mot(chemin_mot)
    if n_max:
        d = d[d[:, 0] < n_max]
    pos = projeter(calib, d[:, 2:6])
    t = np.column_stack([d[:, 0], d[:, 1], pos])
    return t[np.isfinite(t[:, 2:]).all(axis=1)]


def lire_positions(chemin, n_max=None):
    """CSV de track.py (image, id, x_m, y_m) -> tableau (N, 4)."""
    t = np.loadtxt(chemin, delimiter=",", skiprows=1, ndmin=2)[:, :4]
    if n_max:
        t = t[t[:, 0] < n_max]
    return t[np.isfinite(t[:, 2:]).all(axis=1)]


def donnees_hota(gt, trk, n_images, tau):
    """Met annotations et pistes au format attendu par trackeval.metrics.HOTA.eval_sequence :
    par image, identifiants renumérotés à partir de 0 et matrice de ressemblance (annotés x pistes)."""
    ids_gt = {v: i for i, v in enumerate(np.unique(gt[:, 1]).astype(int))}
    ids_trk = {v: i for i, v in enumerate(np.unique(trk[:, 1]).astype(int))} if len(trk) else {}
    gt_par_image = {int(n): gt[gt[:, 0] == n] for n in np.unique(gt[:, 0])}
    trk_par_image = {int(n): trk[trk[:, 0] == n] for n in np.unique(trk[:, 0])}
    vide = np.zeros((0, 4))
    donnees = {"num_timesteps": n_images, "num_gt_ids": len(ids_gt), "num_tracker_ids": len(ids_trk),
               "num_gt_dets": len(gt), "num_tracker_dets": len(trk),
               "gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    ln005 = np.log(0.05)
    for n in range(n_images):
        g, p = gt_par_image.get(n, vide), trk_par_image.get(n, vide)
        donnees["gt_ids"].append(np.array([ids_gt[int(v)] for v in g[:, 1]], dtype=int))
        donnees["tracker_ids"].append(np.array([ids_trk[int(v)] for v in p[:, 1]], dtype=int))
        d2 = ((g[:, None, 2:4] - p[None, :, 2:4]) ** 2).sum(axis=2)
        donnees["similarity_scores"].append(np.exp(ln005 * d2 / tau ** 2))
    return donnees


def evaluer_terrain(pistes, matchs, st, calibrations, brutes=False, tau=5.0, verif=False):
    """GS-HOTA sans attributs des positions de track.py (ou des annotations elles-mêmes si verif).
    Renvoie une liste de dictionnaires, un par match, plus « ensemble » s'il y a plusieurs matchs."""
    hota = importer_trackeval().metrics.HOTA()
    suffixe = "_positions_brutes.csv" if brutes else "_positions.csv"
    matchs = list(matchs)
    if not verif:
        matchs = [m for m in matchs if (pistes / f"{m}{suffixe}").exists()]
        if not matchs:
            raise SystemExit(f"Aucun fichier <match>{suffixe} dans {pistes}")

    resultats, configs, infos = {}, {}, {}
    for m in matchs:
        cfg = {}
        if not verif and (pistes / f"{m}_config.json").exists():
            cfg = json.loads((pistes / f"{m}_config.json").read_text(encoding="utf-8"))
        configs[m] = cfg
        n_max = cfg.get("images_traitees")
        calib = charger_calibration(calibrations, m)
        gt = positions_annotees(st / f"{m}.txt", calib, n_max)
        trk = gt.copy() if verif else lire_positions(pistes / f"{m}{suffixe}", n_max)
        n_images = int(max(gt[:, 0].max(), trk[:, 0].max() if len(trk) else 0)) + 1
        resultats[m] = hota.eval_sequence(donnees_hota(gt, trk, n_images, tau))
        infos[m] = {"images": n_images, "identifiants": len(np.unique(trk[:, 1]))}
    if len(matchs) > 1:
        resultats["ensemble"] = hota.combine_sequences({m: resultats[m] for m in matchs})
        infos["ensemble"] = {"images": sum(i["images"] for i in infos.values()),
                             "identifiants": sum(i["identifiants"] for i in infos.values())}

    nom_pistes = "annotations (verif)" if verif else pistes.name + (" brutes" if brutes else "")
    date = datetime.now().isoformat(timespec="seconds")
    commit = commit_git(Path(__file__).resolve().parents[1])
    lignes = []
    for nom, r in resultats.items():
        cfg = configs.get(nom, configs[matchs[0]])
        lignes.append({"date": date, "pistes": nom_pistes, "match": nom, "tau_m": tau,
                       "GS_HOTA": round(float(np.mean(r["HOTA"])), 4), "DetA": round(float(np.mean(r["DetA"])), 4),
                       "AssA": round(float(np.mean(r["AssA"])), 4), "LocA": round(float(np.mean(r["LocA"])), 4),
                       "identifiants": infos[nom]["identifiants"], "images": infos[nom]["images"],
                       "source": cfg.get("source", ""), "lissage_s": 0 if brutes else cfg.get("lissage", ""),
                       "commit": cfg.get("commit", commit)})
    return lignes


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pistes", type=Path, help="dossier de sortie de track.py (<match>_positions.csv)")
    parser.add_argument("--brutes", action="store_true", help="évaluer <match>_positions_brutes.csv (sans lissage)")
    parser.add_argument("--verif", action="store_true", help="annotations contre elles-mêmes (doit donner 100 %%)")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot",
                        help="dossier mot/ de SoccerTrack v2 (annotations <match>.txt)")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--jeu", choices=list(JEUX) + ["tous"], default="validation")
    parser.add_argument("--matchs", nargs="+", help="remplace --jeu par une liste de matchs")
    parser.add_argument("--tau", type=float, default=5.0, help="tolérance de la gaussienne, en mètres (officiel : 5)")
    parser.add_argument("--sortie", type=Path, default=racine / "results" / "evaluation_terrain.csv")
    args = parser.parse_args()
    if not args.verif and args.pistes is None:
        parser.error("donner --pistes (ou --verif)")

    lignes = evaluer_terrain(args.pistes, args.matchs or matchs_du_jeu(args.jeu), args.st, args.calibrations,
                             args.brutes, args.tau, args.verif)
    print(f"\nGS-HOTA sans attributs (tau = {args.tau:g} m) : {lignes[0]['pistes']}")
    print(f"{'match':10s} {'GS-HOTA':>8s} {'DetA':>6s} {'AssA':>6s} {'LocA':>6s} {'identifiants':>12s}")
    for l in lignes:
        print(f"{l['match']:10s} {l['GS_HOTA']:8.1%} {l['DetA']:6.1%} {l['AssA']:6.1%} "
              f"{l['LocA']:6.1%} {l['identifiants']:12d}")
    ajouter_csv(args.sortie, lignes)
    print(f"Résultats ajoutés dans {args.sortie}")


if __name__ == "__main__":
    main()
