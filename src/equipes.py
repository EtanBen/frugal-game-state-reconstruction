r"""Équipes, gardiens et « autres » (arbitre, juges de touche, personnes hors du terrain) : étape 3.

Les annotations de SoccerTrack ne contiennent que les 22 joueurs. Les pistes de l'arbitre, des juges de
touche et des personnes au bord du terrain comptent donc comme des erreurs. On les repère après coup, piste
par piste, et on les retire. Au passage, chaque joueur reçoit son équipe (couleurs de la mini-carte).

    piste ──> couleur du maillot (médiane, 1 image par seconde) + position médiane sur le terrain (m)
          ──> au bord du terrain la plupart du temps (juge de touche, banc) ........ AUTRE (retirée)
          ──> couleur proche d'une des 2 couleurs d'équipe (écart normalisé) ......... JOUEUR équipe A / B
          ──> couleur isolée + position médiane près d'un but ........................ GARDIEN
          ──> couleur isolée + position médiane au centre ............................. AUTRE (arbitre, retirée)

Couleur du maillot : haut du corps (de 15 % à 50 % de la hauteur de la boîte, moitié centrale en largeur),
pixels d'herbe retirés, médiane en couleurs Lab (L = clarté, a = vert-rouge, b = bleu-jaune).
Les 2 couleurs d'équipe : 2 groupes (k-moyennes) sur les pistes longues (au moins --duree-equipe s).
Écart d'une piste à une équipe : distance Lab divisée, dimension par dimension, par la dispersion de l'équipe
(écart absolu médian x 1,4826, au moins --plancher). Une équipe au maillot blanc varie beaucoup en clarté
(ombre, distance à la caméra) : sans cette normalisation, des joueurs en blanc passaient pour l'arbitre.
Une piste trop courte pour avoir une couleur fiable est gardée telle quelle (équipe inconnue).

Règles choisies le 15 déc. en regardant la validation (117093, 132877) : à confirmer sur le test.

Entrées : dossier de pistes (track.py ou recoller.py), extraits vidéo. Sorties dans --sortie : <match>.txt,
<match>_positions.csv, <match>_positions_brutes.csv sans les pistes « autres », <match>_config.json, et
<match>_equipes.csv (id, rôle, équipe, couleur Lab, position médiane).

Utilisation (console, depuis le dossier du dépôt) :
    python src/equipes.py --pistes results/suivi/apparence/fichier_k1_recolle --sortie results/suivi/apparence/final
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detection import matchs_du_jeu
from evaluer_suivi import ajouter_csv, evaluer
from evaluer_terrain import evaluer_terrain

LONGUEUR, LARGEUR = 105.0, 68.0


def couleurs(pistes_txt, video, pas=25):
    """Couleur médiane du haut du corps de chaque piste (Lab), sur 1 image sur 'pas'."""
    t = np.loadtxt(pistes_txt, delimiter=",", ndmin=2)
    par_image = {}
    for r in t:
        if int(r[0]) % pas == 0:
            par_image.setdefault(int(r[0]), []).append(r)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    mesures, n, derniere = {}, 0, max(par_image)
    while n <= derniere:
        if n in par_image:
            ok, img = cap.read()
            if not ok:
                break
            for r in par_image[n]:
                x, y, w, h = r[2:6]
                x1, x2 = int(max(0, x + 0.25 * w)), int(x + 0.75 * w)
                y1, y2 = int(max(0, y + 0.15 * h)), int(y + 0.50 * h)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                morceau = img[y1:y2, x1:x2]
                hsv = cv2.cvtColor(morceau, cv2.COLOR_BGR2HSV).reshape(-1, 3)
                herbe = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
                lab = cv2.cvtColor(morceau, cv2.COLOR_BGR2LAB).reshape(-1, 3)[~herbe]
                if len(lab) >= 4:
                    mesures.setdefault(int(r[1]), []).append(np.median(lab, axis=0))
        elif not cap.grab():
            break
        n += 1
    cap.release()
    return {k: (np.median(np.array(v), axis=0), len(v)) for k, v in mesures.items()}


def deux_moyennes(X, poids, iterations=50):
    """k-moyennes à 2 groupes (pondéré), départ : les deux points les plus éloignés en clarté."""
    c = np.array([X[np.argmin(X[:, 0])], X[np.argmax(X[:, 0])]], dtype=float)
    for _ in range(iterations):
        e = np.argmin(((X[:, None, :] - c[None]) ** 2).sum(2), axis=1)
        c = np.array([np.average(X[e == j], axis=0, weights=poids[e == j]) if (e == j).any() else c[j]
                      for j in range(2)])
    return c


def classer(t, pos, coul, args):
    """Rôle et équipe de chaque piste. Renvoie {id: dict}."""
    res = {}
    for k in (int(v) for v in np.unique(t[:, 1])):  # entiers Python (écriture JSON)
        p = pos[pos[:, 1] == k]
        p = p[np.isfinite(p[:, 2:4]).all(axis=1)]
        x, y = (np.median(p[:, 2]), np.median(p[:, 3])) if len(p) else (np.nan, np.nan)
        res[k] = {"id": k, "lignes": int((t[:, 1] == k).sum()), "x_med": round(float(x), 1),
                  "y_med": round(float(y), 1), "role": "joueur", "equipe": "", "L": "", "a": "", "b": "",
                  "ecart": ""}
        if k in coul:
            res[k].update(zip("Lab", (round(float(v), 1) for v in coul[k][0])))
    longues = [k for k in res if k in coul and coul[k][1] >= args.duree_equipe]
    X = np.array([coul[k][0] for k in longues], dtype=float)
    centres = deux_moyennes(X, np.array([coul[k][1] for k in longues], dtype=float))
    groupe = np.argmin(((X[:, None, :] - centres[None]) ** 2).sum(2), axis=1)
    dispersion = []
    for j in range(2):
        Y = X[groupe == j]
        med = np.median(Y, axis=0)
        dispersion.append(np.maximum(1.4826 * np.median(np.abs(Y - med), axis=0), args.plancher))
    dispersion = np.array(dispersion)
    for k, r in res.items():
        bord = (r["y_med"] < args.bord or r["y_med"] > LARGEUR - args.bord or
                r["x_med"] < 0 or r["x_med"] > LONGUEUR)
        if bord:
            r["role"] = "autre (bord)"
            continue
        if k not in coul:
            continue  # trop courte pour une couleur : gardée, équipe inconnue
        d = np.sqrt((((coul[k][0] - centres) / dispersion) ** 2).sum(1))
        r["ecart"] = round(float(d.min()), 2)
        if d.min() <= args.ecart_couleur:
            r["equipe"] = "AB"[int(np.argmin(d))]
        elif r["x_med"] < args.zone_but or r["x_med"] > LONGUEUR - args.zone_but:
            r["role"] = "gardien"
        else:
            r["role"] = "autre (arbitre)"
    return res, centres, dispersion


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pistes", type=Path, required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--bord", type=float, default=1.0,
                        help="position médiane à moins de --bord m d'une ligne de touche (ou hors du terrain) : autre")
    parser.add_argument("--ecart-couleur", type=float, default=4.0,
                        help="écart normalisé maximal à une couleur d'équipe pour être joueur de cette équipe")
    parser.add_argument("--plancher", type=float, default=6.0, help="dispersion minimale d'une équipe (unités Lab)")
    parser.add_argument("--zone-but", type=float, default=30.0,
                        help="couleur isolée et position médiane à moins de --zone-but m d'une ligne de but : gardien")
    parser.add_argument("--duree-equipe", type=int, default=10,
                        help="secondes de couleur mesurée pour qu'une piste serve à trouver les couleurs d'équipe")
    parser.add_argument("--resultats", type=Path, default=racine / "results" / "equipes.csv")
    parser.add_argument("--matchs", nargs="+", help="matchs à traiter (défaut : la validation)")
    parser.add_argument("--sans-evaluation", action="store_true", help="classe seulement (match sans annotations)")
    args = parser.parse_args()

    matchs = [m for m in (args.matchs or matchs_du_jeu("validation")) if (args.pistes / f"{m}.txt").exists()]
    args.sortie.mkdir(parents=True, exist_ok=True)
    for m in matchs:
        t = np.loadtxt(args.pistes / f"{m}.txt", delimiter=",", ndmin=2)
        pos = np.loadtxt(args.pistes / f"{m}_positions_brutes.csv", delimiter=",", skiprows=1, ndmin=2)
        coul = couleurs(args.pistes / f"{m}.txt", args.st / "clips" / f"{m}.mp4")
        res, centres, dispersion = classer(t, pos, coul, args)
        retirees = {k for k, r in res.items() if r["role"].startswith("autre")}
        garde = ~np.isin(t[:, 1].astype(int), list(retirees))
        lignes = [f"{int(l[0])},{int(l[1])},{l[2]:.2f},{l[3]:.2f},{l[4]:.2f},{l[5]:.2f},-1,-1,-1,-1" for l in t[garde]]
        (args.sortie / f"{m}.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
        for nom in ("_positions.csv", "_positions_brutes.csv"):
            texte = (args.pistes / f"{m}{nom}").read_text(encoding="utf-8").splitlines()
            gardees = [texte[0]] + [l for l in texte[1:] if int(l.split(",")[1]) not in retirees]
            (args.sortie / f"{m}{nom}").write_text("\n".join(gardees) + "\n", encoding="utf-8")
        champs = ["id", "role", "equipe", "lignes", "x_med", "y_med", "L", "a", "b", "ecart"]
        (args.sortie / f"{m}_equipes.csv").write_text(
            "\n".join([",".join(champs)] + [",".join(str(r[c]) for c in champs) for r in res.values()]) + "\n",
            encoding="utf-8")
        cfg = json.loads((args.pistes / f"{m}_config.json").read_text(encoding="utf-8"))
        cfg.update({"equipes": {k: v for k, v in vars(args).items() if k in ("bord", "ecart_couleur", "plancher",
                                                                         "zone_but", "duree_equipe")},
                    "couleurs_equipes_Lab": centres.round(1).tolist(), "pistes_retirees": sorted(retirees),
                    "identifiants_avant_equipes": cfg.get("identifiants"),
                    "identifiants": int(len(np.unique(t[garde, 1])))})
        (args.sortie / f"{m}_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        roles = {}
        for r in res.values():
            roles[r["role"]] = roles.get(r["role"], 0) + 1
        print(f"{m} : couleurs d'équipe (Lab) {centres.round(0).tolist()} ; pistes par rôle {roles} ; "
              f"retirées {sorted(retirees)}")

    if args.sans_evaluation:
        return
    boites = evaluer(args.sortie, matchs, args.st)[-1]
    terrain = evaluer_terrain(args.sortie, matchs, args.st, racine / "calibrations")[-1]
    ligne = {"pistes": args.pistes.name, "bord": args.bord, "ecart_couleur": args.ecart_couleur,
             "zone_but": args.zone_but, "HOTA": boites["HOTA"], "DetA": boites["DetA"], "AssA": boites["AssA"],
             "IDF1": boites["IDF1"], "identifiants": boites["identifiants"], "GS_HOTA": terrain["GS_HOTA"],
             "GS_DetA": terrain["DetA"], "date": boites["date"], "commit": boites["commit"]}
    ajouter_csv(args.resultats, [ligne])
    print(f"HOTA {ligne['HOTA']:.1%} (DetA {ligne['DetA']:.1%}, AssA {ligne['AssA']:.1%}) ; GS-HOTA {ligne['GS_HOTA']:.1%} ; "
          f"identifiants {ligne['identifiants']}")


if __name__ == "__main__":
    main()
