r"""Réglage du suivi (ByteTrack) sur la validation : un paramètre à la fois, puis la combinaison des meilleurs.

Pour chaque réglage, track.py est lancé sur les 2 matchs de validation à partir des fichiers de détections
(results/detections/<modèle>/), puis évalué avec les deux mesures du projet :
  HOTA (boîtes, src/evaluer_suivi.py)        -> critère de choix (mesure du SoccerTrack Challenge)
  GS-HOTA (terrain, src/evaluer_terrain.py)  -> vérification sur notre vraie sortie

    passe 1 : réglage de base, puis chaque paramètre changé SEUL (les autres à leur valeur de base)
    passe 2 : pour chaque paramètre, la meilleure valeur de la passe 1, SI elle gagne au moins --gain-min
              (0,5 point de HOTA par défaut) sur la base ; on mesure cette combinaison
              (les effets ne s'additionnent pas toujours : seule la mesure le dit)
Le seuil de gain évite de garder des réglages dont l'effet n'est que du bruit : choisis sur la validation,
ils la flatteraient sans rien apporter sur le test.

Résultats dans results/reglage_suivi.csv (une ligne par réglage, ensemble des 2 matchs) et pistes dans
results/suivi/reglage/<réglage>/ (non versionnées). Un réglage déjà mesuré n'est pas relancé : le script
peut être interrompu et relancé. Environ 1 min 30 par réglage (2 matchs), soit 25 à 30 min en tout.
Les temps de calcul ne comptent pas ici (seule la qualité est mesurée) : le PC peut servir pendant ce temps.

Utilisation (console, depuis le dossier du dépôt) :
    python src/regler_suivi.py
    python src/regler_suivi.py --images 1500      (essai rapide sur le début des extraits)
    python src/regler_suivi.py --essai sortie-boite=detectee expansion=0.3      (un seul réglage)
    python src/regler_suivi.py --apparences results/apparences/osnet_x1_0_msmt17 --grille-apparence
        (étape 2 : réglage retenu + apparence, plusieurs poids w et mémoires ema)
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from detection import matchs_du_jeu
from evaluer_suivi import ajouter_csv, evaluer
from evaluer_terrain import evaluer_terrain

# Base = réglage d'origine d'Etan (25 nov.), pour que les essais restent comparables à results/reglage_suivi.csv.
# Valeurs retenues le 14 déc. (désormais par défaut dans track.py) : sortie-boite=detectee, expansion=0.3.
BASE = {"sortie-boite": "kalman", "seuil-haut": 0.5, "iou-min": 0.2, "iou-min2": 0.5,
        "expansion": 0.6, "memoire": 5.0, "duree-min": 0.0, "poids-apparence": 0.0, "ema": 0.9,
        "chevauchement": 0.0, "poids-chevauche": 0.5}
RETENU = {"sortie-boite": "detectee", "expansion": 0.3}  # étape 1 (14 déc.)
RETENU_APPARENCE = {"sortie-boite": "detectee", "expansion": 1.0, "poids-apparence": 1.0, "ema": 0.95}  # 15 déc.
GRILLE_APPARENCE = [{"poids-apparence": w} for w in (0.25, 0.5, 0.75, 0.85, 0.95, 1.0)] + \
                   [{"poids-apparence": 0.5, "ema": e} for e in (0.8, 0.95)]
# Chevauchements (15 déc.) : poids de l'apparence réduit pour les détections qui en chevauchent une autre.
GRILLE_CHEVAUCHEMENT = [{"chevauchement": c, "poids-chevauche": w} for c in (0.1, 0.2, 0.3) for w in (0.0, 0.5, 0.8)] + \
    [{"chevauchement": c, "poids-chevauche": 0.5} for c in (0.4, 0.5)] + \
    [{"chevauchement": 0.3, "poids-chevauche": w} for w in (0.3, 0.65)]
# Avec OSNet réentraîné (15 déc.), w = 1 est le meilleur : l'apparence décide seule parmi les joueurs dont la
# boîte est assez proche. Cette « porte » (IoU étendu >= iou-min) et la mémoire de l'apparence sont à régler à nouveau.
GRILLE_PORTE = [{"poids-apparence": 1.0, **v} for v in
                [{"expansion": e} for e in (0.6, 1.0)] + [{"iou-min": i} for i in (0.1, 0.3)] +
                [{"ema": e} for e in (0.8, 0.95)] + [{"memoire": m} for m in (2.0, 10.0)]]
VARIANTES = {
    "sortie-boite": ["detectee"],          # boîte détectée au lieu de celle du Kalman
    "seuil-haut": [0.3, 0.4, 0.6, 0.7],    # détection « sûre » (1re association, création de pistes)
    "iou-min": [0.1, 0.3],                 # recouvrement minimal, 1re association
    "iou-min2": [0.3, 0.7],                # recouvrement minimal, 2e association (détections peu sûres)
    "expansion": [0.3, 1.0],               # IoU étendu
    "memoire": [2.0, 10.0],                # secondes avant d'oublier un joueur sans boîte
    "duree-min": [0.5, 1.0],               # pistes plus courtes retirées après coup
}


def nom_reglage(reglage, apparences=None):
    diff = [f"{k}={v}" for k, v in reglage.items() if v != BASE[k]]
    nom = "base" if not diff else "+".join(diff)
    return f"[{apparences.name}] {nom}" if apparences and reglage["poids-apparence"] > 0 else nom


def mesurer(reglage, racine, args, deja):
    nom = nom_reglage(reglage, args.apparences)
    if nom in deja:
        print(f"  {nom:45s} déjà mesuré : HOTA {float(deja[nom]['HOTA']):.1%}")
        return deja[nom]
    dossier = racine / "results" / "suivi" / "reglage" / nom.replace("=", "_").replace("[", "").replace("] ", "_")
    t0 = time.time()
    for m in args.matchs:
        commande = [sys.executable, str(racine / "src" / "track.py"), "--match", m, "--source", "fichier",
                    "--detections", str(racine / "results" / "detections" / args.modele / f"{m}.txt"),
                    "--outdir", str(dossier), "--images", str(args.images)]
        for k, v in reglage.items():
            commande += [f"--{k}", str(v)]
        if args.apparences and reglage["poids-apparence"] > 0:
            commande += ["--apparences", str(args.apparences)]
        subprocess.run(commande, check=True, stdout=subprocess.DEVNULL, cwd=racine)
    pistes = dossier / "fichier_k1"
    boites = [l for l in evaluer(pistes, args.matchs, args.st) if l["match"] in ("ensemble", args.matchs[0])][-1]
    terrain = [l for l in evaluer_terrain(pistes, args.matchs, args.st, racine / "calibrations")
               if l["match"] in ("ensemble", args.matchs[0])][-1]
    ligne = {"reglage": nom, **reglage, "HOTA": boites["HOTA"], "DetA": boites["DetA"], "AssA": boites["AssA"],
             "LocA": boites["LocA"], "IDSW": boites["IDSW"], "IDF1": boites["IDF1"], "identifiants": boites["identifiants"],
             "GS_HOTA": terrain["GS_HOTA"], "GS_AssA": terrain["AssA"], "images": args.images or "toutes",
             "commit": boites["commit"], "date": boites["date"]}
    print(f"  {nom:45s} HOTA {ligne['HOTA']:.1%}  AssA {ligne['AssA']:.1%}  GS-HOTA {ligne['GS_HOTA']:.1%}  "
          f"identifiants {ligne['identifiants']}  ({time.time() - t0:.0f} s)")
    ajouter_csv(args.sortie, [ligne])  # réécrit le fichier si de nouvelles colonnes apparaissent
    deja[nom] = ligne
    return ligne


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modele", default="yolov8n_soccertrack", help="dossier de results/detections/")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--images", type=int, default=0, help="images traitées par match (0 = tout l'extrait)")
    parser.add_argument("--sortie", type=Path, default=None)
    parser.add_argument("--essai", nargs="+", metavar="PARAM=VALEUR",
                        help="mesure seulement ce réglage (les autres paramètres à leur valeur de base)")
    parser.add_argument("--apparences", type=Path, help="dossier de src/generer_apparences.py")
    parser.add_argument("--grille-apparence", action="store_true",
                        help="réglage retenu à l'étape 1 + apparence, pour plusieurs poids et mémoires")
    parser.add_argument("--grille-porte", action="store_true",
                        help="réglage retenu + apparence w = 1 : porte de proximité, mémoire de l'apparence et des pistes")
    parser.add_argument("--grille-chevauchement", action="store_true",
                        help="réglage retenu avec l'apparence + prise en compte des chevauchements")
    parser.add_argument("--gain-min", type=float, default=0.005,
                        help="gain de HOTA minimal (0,005 = 0,5 point) pour garder un réglage en passe 2")
    args = parser.parse_args()
    args.matchs = matchs_du_jeu("validation")
    if args.sortie is None:
        suffixe = f"_{args.images}images" if args.images else ""
        args.sortie = racine / "results" / f"reglage_suivi{suffixe}.csv"

    deja = {}
    if args.sortie.exists():
        with args.sortie.open(newline="", encoding="utf-8") as f:
            deja = {l["reglage"]: l for l in csv.DictReader(f)}

    if args.grille_apparence:
        if not args.apparences:
            raise SystemExit("--grille-apparence demande --apparences")
        print("Étape 2 : réglage retenu + apparence")
        mesurer({**BASE, **RETENU}, racine, args, deja)
        for variante in GRILLE_APPARENCE:
            mesurer({**BASE, **RETENU, **variante}, racine, args, deja)
        return

    if args.grille_chevauchement:
        if not args.apparences:
            raise SystemExit("--grille-chevauchement demande --apparences")
        print("Chevauchements : réglage retenu avec l'apparence, puis variantes")
        for variante in [{}] + GRILLE_CHEVAUCHEMENT:
            mesurer({**BASE, **RETENU_APPARENCE, **variante}, racine, args, deja)
        return

    if args.grille_porte:
        if not args.apparences:
            raise SystemExit("--grille-porte demande --apparences")
        print("Étape 2 : apparence seule parmi les joueurs proches (w = 1), réglage de la porte")
        for variante in [{"poids-apparence": 1.0}] + GRILLE_PORTE:
            mesurer({**BASE, **RETENU, **variante}, racine, args, deja)
        return

    if args.essai:
        reglage = dict(BASE)
        for e in args.essai:
            k, v = e.split("=")
            if k not in BASE:
                raise SystemExit(f"paramètre inconnu : {k} (connus : {', '.join(BASE)})")
            reglage[k] = v if isinstance(BASE[k], str) else float(v)
        mesurer(reglage, racine, args, deja)
        return

    print("Passe 1 : un paramètre à la fois")
    base = mesurer(dict(BASE), racine, args, deja)
    meilleurs = {}
    for param, valeurs in VARIANTES.items():
        candidats = [(float(base["HOTA"]), BASE[param])]
        for v in valeurs:
            r = mesurer({**BASE, param: v}, racine, args, deja)
            candidats.append((float(r["HOTA"]), v))
        hota, valeur = max(candidats, key=lambda c: c[0])
        meilleurs[param] = valeur if hota >= float(base["HOTA"]) + args.gain_min else BASE[param]

    print("\nPasse 2 : combinaison des meilleures valeurs")
    combinaison = {**BASE, **meilleurs}
    final = mesurer(combinaison, racine, args, deja)

    print("\nClassement (HOTA boîtes, validation) :")
    for nom, l in sorted(deja.items(), key=lambda kv: -float(kv[1]["HOTA"])):
        print(f"  {float(l['HOTA']):6.1%}  GS-HOTA {float(l['GS_HOTA']):6.1%}  {nom}")
    print(f"\nRéglage retenu : {nom_reglage(combinaison)}  (HOTA {float(final['HOTA']):.1%}, "
          f"base {float(base['HOTA']):.1%})")
    print(f"Résultats dans {args.sortie}")


if __name__ == "__main__":
    main()
