r"""Recollage des pistes après coup (étape 4 du suivi amélioré), à la manière du « Connector » de GTA-Link.

Un joueur perdu (occlusion, groupe de joueurs) puis retrouvé reçoit un nouveau numéro : sa trajectoire est
coupée en plusieurs morceaux de pistes. Comme on traite la vidéo après coup, on peut les relier.

    temps ─────────────────────────────────────────────>
    piste A  ████████████░                  fin de A
    piste B                ░░░░░█████████   début de B : même joueur ?

On relie la fin d'une piste A au début d'une piste B si :
  1. B commence après la fin de A, au plus --ecart-max secondes plus tard ;
  2. la distance SUR LE TERRAIN entre la fin de A et le début de B est atteignable :
     distance <= vitesse maximale x durée du trou + marge (positions en mètres, notre calibration) ;
  3. leurs apparences moyennes se ressemblent : 1 - cosinus <= --seuil (OSNet réentraîné).
Les paires sont reliées de la plus ressemblante à la moins ressemblante ; chaque piste a au plus un successeur
et un prédécesseur (des chaînes), donc deux morceaux d'une même chaîne ne se chevauchent jamais dans le temps.
Chaque chaîne prend le numéro de son premier morceau.

Entrées (dossier de track.py lancé avec --apparences) : <match>.txt, <match>_positions_brutes.csv,
<match>_apparences.npy (mêmes lignes, même ordre), <match>_config.json.
Sorties (même format, mesurables par evaluer_suivi.py et evaluer_terrain.py) : <match>.txt,
<match>_positions_brutes.csv, <match>_positions.csv (lissées comme dans track.py), <match>_config.json.

Utilisation (console, depuis le dossier du dépôt) :
    python src/recoller.py --pistes results/suivi/fichier_k1 --sortie results/suivi/fichier_k1_recolle
    python src/recoller.py --pistes results/suivi/fichier_k1 --grille      (réglage sur la validation)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from detection import matchs_du_jeu
from evaluer_suivi import ajouter_csv, evaluer
from evaluer_terrain import evaluer_terrain
from lissage import lisser

FPS = 25.0


def lire(dossier, match):
    mot = np.loadtxt(dossier / f"{match}.txt", delimiter=",", ndmin=2)
    pos = np.loadtxt(dossier / f"{match}_positions_brutes.csv", delimiter=",", skiprows=1, ndmin=2)
    vec = np.load(dossier / f"{match}_apparences.npy").astype(np.float32)
    cfg = json.loads((dossier / f"{match}_config.json").read_text(encoding="utf-8"))
    if not (len(mot) == len(pos) == len(vec)) or not (mot[:, :2] == pos[:, :2]).all():
        raise SystemExit(f"{dossier}/{match} : pistes, positions et apparences ne sont pas alignées "
                         "(relancer track.py avec --apparences)")
    return mot, pos, vec, cfg


def morceaux(pos, vec, bord=5):
    """Un résumé par piste : images de début et de fin, position (m) au début et à la fin (médiane des
    'bord' premières / dernières positions connues), apparence moyenne des images détectées."""
    res = {}
    for ident in np.unique(pos[:, 1]).astype(int):
        idx = np.where(pos[:, 1] == ident)[0]
        idx = idx[np.argsort(pos[idx, 0])]
        p = pos[idx]
        ok = np.isfinite(p[:, 2:4]).all(axis=1)
        v = vec[idx]
        vus = np.linalg.norm(v, axis=1) > 0.5
        moyenne = None
        if vus.any():
            m = v[vus].mean(axis=0)
            moyenne = m / np.linalg.norm(m)
        res[ident] = {"debut": int(p[0, 0]), "fin": int(p[-1, 0]),
                      "pos_debut": np.median(p[ok][:bord, 2:4], axis=0) if ok.any() else None,
                      "pos_fin": np.median(p[ok][-bord:, 2:4], axis=0) if ok.any() else None,
                      "apparence": moyenne}
    return res


def chaines(resumes, seuil, ecart_max, vitesse_max, marge):
    """Relie les pistes (voir l'en-tête). Renvoie {ancien numéro: nouveau numéro} et le nombre de liaisons."""
    ids = sorted(resumes)
    paires = []
    for a in ids:
        A = resumes[a]
        if A["apparence"] is None or A["pos_fin"] is None:
            continue
        for b in ids:
            B = resumes[b]
            if b == a or B["apparence"] is None or B["pos_debut"] is None:
                continue
            trou = B["debut"] - A["fin"]
            if trou < 1 or trou > ecart_max * FPS:
                continue
            if np.linalg.norm(B["pos_debut"] - A["pos_fin"]) > vitesse_max * trou / FPS + marge:
                continue
            d = 1.0 - float(A["apparence"] @ B["apparence"])
            if d <= seuil:
                paires.append((d, a, b))
    paires.sort()
    suivant, precedent = {}, {}
    for d, a, b in paires:
        if a in suivant or b in precedent:
            continue
        suivant[a], precedent[b] = b, a
    nouveau = {}
    for i in ids:
        if i in precedent:
            continue
        tete, j = i, i
        while j is not None:
            nouveau[j] = tete
            j = suivant.get(j)
    return nouveau, len(suivant)


def recoller_match(dossier, sortie, match, reglage):
    mot, pos, vec, cfg = lire(dossier, match)
    nouveau, liaisons = chaines(morceaux(pos, vec), **reglage)
    ids = np.array([nouveau[int(i)] for i in mot[:, 1]])
    mot[:, 1], pos[:, 1] = ids, ids
    sortie.mkdir(parents=True, exist_ok=True)
    lignes = [f"{int(l[0])},{int(l[1])},{l[2]:.2f},{l[3]:.2f},{l[4]:.2f},{l[5]:.2f},-1,-1,-1,-1" for l in mot]
    (sortie / f"{match}.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")

    def ecrire(chemin, t):
        texte = ["image,id,x_m,y_m"] + [f"{int(a)},{int(b)},{c:.2f},{d:.2f}" for a, b, c, d in t]
        chemin.write_text("\n".join(texte) + "\n", encoding="utf-8")
    ecrire(sortie / f"{match}_positions_brutes.csv", pos)
    lisse = pos
    if cfg.get("lissage", 0) and cfg["lissage"] > 0:
        lisse = lisser(pos, int(round(cfg["lissage"] * FPS)) | 1, "savgol")
    ecrire(sortie / f"{match}_positions.csv", lisse)
    cfg.update({"recollage": reglage, "liaisons": liaisons, "identifiants_avant": cfg.get("identifiants"),
                "identifiants": len(np.unique(ids))})
    (sortie / f"{match}_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return liaisons, len(np.unique(ids))


REGLAGE = {"seuil": 0.3, "ecart_max": 10.0, "vitesse_max": 8.0, "marge": 2.0}
GRILLE = ([{"seuil": s} for s in (0.1, 0.2, 0.3, 0.4, 0.5)] + [{"ecart_max": e} for e in (2.0, 5.0, 30.0)] +
          [{"vitesse_max": v} for v in (5.0, 12.0)] + [{"marge": m} for m in (0.5, 5.0)])


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pistes", type=Path, required=True, help="dossier de track.py lancé avec --apparences")
    parser.add_argument("--sortie", type=Path, help="dossier des pistes recollées (défaut : <pistes>_recolle)")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--seuil", type=float, default=REGLAGE["seuil"], help="1 - cosinus maximal entre apparences")
    parser.add_argument("--ecart-max", type=float, default=REGLAGE["ecart_max"], help="trou maximal (s)")
    parser.add_argument("--vitesse-max", type=float, default=REGLAGE["vitesse_max"], help="vitesse maximale (m/s)")
    parser.add_argument("--marge", type=float, default=REGLAGE["marge"], help="marge de distance (m)")
    parser.add_argument("--grille", action="store_true", help="un paramètre à la fois autour du réglage par défaut")
    parser.add_argument("--resultats", type=Path, default=racine / "results" / "recollage.csv")
    parser.add_argument("--matchs", nargs="+", help="matchs à traiter (défaut : la validation)")
    parser.add_argument("--sans-evaluation", action="store_true", help="recolle seulement (match sans annotations)")
    args = parser.parse_args()
    matchs = [m for m in (args.matchs or matchs_du_jeu("validation"))
              if (args.pistes / f"{m}_apparences.npy").exists()]
    if not matchs:
        raise SystemExit(f"Aucun <match>_apparences.npy dans {args.pistes} (relancer track.py avec --apparences)")

    base = {"seuil": args.seuil, "ecart_max": args.ecart_max, "vitesse_max": args.vitesse_max, "marge": args.marge}
    reglages = [base] + ([{**base, **v} for v in GRILLE] if args.grille else [])
    print(f"{'réglage':45s} {'HOTA':>6s} {'AssA':>6s} {'GS-HOTA':>8s} {'IDSW':>5s} {'identifiants':>12s}")
    for reglage in reglages:
        nom = "_".join(f"{k}{v:g}" for k, v in reglage.items())
        sortie = args.sortie or args.pistes.parent / (args.pistes.name + "_recolle")
        if args.grille:
            sortie = racine / "results" / "suivi" / "recollage" / nom
        liaisons = sum(recoller_match(args.pistes, sortie, m, reglage)[0] for m in matchs)
        if args.sans_evaluation:
            print(f"{nom} : {liaisons} liaisons -> {sortie}")
            continue
        boites = evaluer(sortie, matchs, args.st)[-1]
        terrain = evaluer_terrain(sortie, matchs, args.st, racine / "calibrations")[-1]
        ligne = {"pistes": args.pistes.name, **reglage, "liaisons": liaisons, "HOTA": boites["HOTA"],
                 "DetA": boites["DetA"], "AssA": boites["AssA"], "IDSW": boites["IDSW"],
                 "identifiants": boites["identifiants"], "GS_HOTA": terrain["GS_HOTA"], "GS_AssA": terrain["AssA"],
                 "date": boites["date"], "commit": boites["commit"]}
        ajouter_csv(args.resultats, [ligne])
        print(f"{nom:45s} {ligne['HOTA']:6.1%} {ligne['AssA']:6.1%} {ligne['GS_HOTA']:8.1%} {ligne['IDSW']:5d} "
              f"{ligne['identifiants']:12d}")
    print(f"Résultats ajoutés dans {args.resultats}")


if __name__ == "__main__":
    main()
