r"""Mini-carte : vue de dessus du terrain avec les joueurs suivis, à partir des positions en mètres.

Entrée : <match>_positions.csv écrit par src/track.py, déjà lissé dans le temps (image, id, x_m, y_m ; origine au coin,
y = 0 sur la ligne de touche opposée à la caméra, donc en haut de la carte comme dans l'image).
Sortie : une vidéo (et, en option, une image PNG pour les diapositives), avec au choix la vidéo
d'origine au-dessus de la carte (--avec-video), pour montrer le pipeline complet :

    image de la caméra  ──>  détection + suivi  ──>  positions (m)  ──>  mini-carte

Couleurs : avec un fichier <match>_equipes.csv à côté des positions (src/equipes.py, lu automatiquement),
chaque joueur prend la couleur réelle du maillot de son équipe, les gardiens la couleur de leur maillot ;
sinon, une couleur par numéro de piste.
Traces : les 2 dernières secondes de chaque joueur.
--annotations marque d'une croix rouge chaque joueur annoté sans piste à moins de 1,5 m
(joueur raté par le pipeline) et ajoute une légende. La balle n'est ni détectée ni annotée.

Utilisation (console, depuis le dossier du dépôt) :
    python src/mini_carte.py --match 117093 --positions results/suivi/fichier_k1/117093_positions.csv --images 750 --avec-video
    python src/mini_carte.py --match 117093 --positions ... --png 300      (une seule image, pour une diapositive)
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from calibration import charger_calibration
from projection import lire_mot, projeter

LONGUEUR, LARGEUR = 105.0, 68.0


def dessiner_terrain(echelle, marge):
    """Terrain vu de dessus (aux dimensions réglementaires) : image BGR et fonction mètres -> pixels."""
    w, h = int(LONGUEUR * echelle + 2 * marge), int(LARGEUR * echelle + 2 * marge)
    fond = np.full((h, w, 3), (40, 120, 40), np.uint8)
    for i in range(0, 21):  # bandes de tonte, pour le repère visuel
        if i % 2:
            x0, x1 = int(marge + i * LONGUEUR / 20 * echelle), int(marge + (i + 1) * LONGUEUR / 20 * echelle)
            fond[:, x0:x1] = (45, 130, 45)
    p = lambda x, y: (int(round(marge + x * echelle)), int(round(marge + y * echelle)))
    blanc, e = (235, 235, 235), 2
    cv2.rectangle(fond, p(0, 0), p(LONGUEUR, LARGEUR), blanc, e)
    cv2.line(fond, p(LONGUEUR / 2, 0), p(LONGUEUR / 2, LARGEUR), blanc, e)
    cv2.circle(fond, p(LONGUEUR / 2, LARGEUR / 2), int(9.15 * echelle), blanc, e)
    cv2.circle(fond, p(LONGUEUR / 2, LARGEUR / 2), 3, blanc, -1)
    for cote in (0, 1):
        sx = (lambda x: x) if cote == 0 else (lambda x: LONGUEUR - x)
        cv2.rectangle(fond, p(sx(0), LARGEUR / 2 - 20.16), p(sx(16.5), LARGEUR / 2 + 20.16), blanc, e)
        cv2.rectangle(fond, p(sx(0), LARGEUR / 2 - 9.16), p(sx(5.5), LARGEUR / 2 + 9.16), blanc, e)
        cv2.circle(fond, p(sx(11), LARGEUR / 2), 3, blanc, -1)
        cv2.rectangle(fond, p(sx(0), LARGEUR / 2 - 3.66), p(sx(-1.5), LARGEUR / 2 + 3.66), blanc, e)  # but
        angle0 = -53 if cote == 0 else 127  # arc de la surface : la partie hors de la surface
        cv2.ellipse(fond, p(sx(11), LARGEUR / 2), (int(9.15 * echelle),) * 2, 0, angle0, angle0 + 106, blanc, e)
    return fond, p


def croix(image, centre, r):
    """Croix rouge (contour sombre pour rester lisible sur l'herbe), de la taille d'un point de joueur."""
    x, y = centre
    d = int(r * 0.75)
    for epaisseur, teinte in ((7, (20, 20, 20)), (4, (40, 40, 230))):
        cv2.line(image, (x - d, y - d), (x + d, y + d), teinte, epaisseur, cv2.LINE_AA)
        cv2.line(image, (x - d, y + d), (x + d, y - d), teinte, epaisseur, cv2.LINE_AA)


def couleur(ident):
    rng = np.random.default_rng(int(ident) * 7919)
    return tuple(int(c) for c in rng.integers(80, 256, 3))


def lab_vers_bgr(lab):
    """Couleur Lab d'OpenCV (8 bits) -> BGR."""
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_LAB2BGR)[0, 0])


def lire_equipes(chemin):
    """<match>_equipes.csv -> ({id: couleur BGR}, {libellé: couleur BGR} pour la légende).
    Équipes : couleur médiane des maillots de leurs pistes ; gardiens : leur propre couleur."""
    lignes = [l.split(",") for l in chemin.read_text(encoding="utf-8").splitlines()]
    tete, lignes = lignes[0], lignes[1:]
    i = {c: k for k, c in enumerate(tete)}
    lab = lambda l: [float(l[i["L"]]), float(l[i["a"]]), float(l[i["b"]])]
    equipes = {}
    for l in lignes:
        if l[i["equipe"]] and l[i["L"]]:
            equipes.setdefault(l[i["equipe"]], []).append(lab(l))
    teinte = {e: lab_vers_bgr(np.median(v, axis=0)) for e, v in equipes.items()}
    couleurs, legende = {}, {f"equipe {e}": c for e, c in sorted(teinte.items())}
    for l in lignes:
        ident = int(l[i["id"]])
        if l[i["role"]] == "gardien" and l[i["L"]]:
            couleurs[ident] = lab_vers_bgr(lab(l))
        elif l[i["equipe"]] in teinte:
            couleurs[ident] = teinte[l[i["equipe"]]]
        else:
            couleurs[ident] = (160, 160, 160)  # équipe inconnue (piste trop courte)
    return couleurs, legende


def contraste(c):
    """Texte et contour lisibles sur un point de couleur c (BGR)."""
    clair = 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2] > 110
    return ((20, 20, 20), (20, 20, 20)) if clair else ((240, 240, 240), (240, 240, 240))


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", required=True)
    parser.add_argument("--positions", type=Path, required=True, help="<match>_positions.csv de track.py")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--debut", type=int, default=0, help="première image")
    parser.add_argument("--images", type=int, default=750, help="nombre d'images (750 = 30 s)")
    parser.add_argument("--avec-video", action="store_true", help="la vidéo d'origine au-dessus de la carte")
    parser.add_argument("--annotations", action="store_true", help="croix rouge pour chaque joueur annoté non suivi, et légende")
    parser.add_argument("--png", type=int, default=None, help="n'écrire qu'une image PNG, de ce numéro d'image")
    parser.add_argument("--echelle", type=float, default=10.0, help="pixels par mètre sur la carte")
    parser.add_argument("--taille-points", type=int, default=14, help="rayon des points des joueurs (pixels)")
    parser.add_argument("--sortie", type=Path, default=None)
    parser.add_argument("--equipes", type=Path, default=None,
                        help="<match>_equipes.csv (défaut : à côté des positions, s'il existe)")
    args = parser.parse_args()
    chemin_eq = args.equipes or args.positions.with_name(f"{args.match}_equipes.csv")
    couleurs_eq, legende_eq = lire_equipes(chemin_eq) if chemin_eq.exists() else ({}, {})
    teinte = lambda ident: couleurs_eq.get(int(ident), couleur(ident)) if couleurs_eq else couleur(ident)

    pos = np.loadtxt(args.positions, delimiter=",", skiprows=1, ndmin=2)
    fond, p = dessiner_terrain(args.echelle, marge=30)
    gt_pos = {}
    if args.annotations:
        calib = charger_calibration(args.calibrations, args.match)
        gt = lire_mot(args.st / f"{args.match}.txt")
        xy = projeter(calib, gt[:, 2:6])
        for n in np.unique(gt[:, 0]).astype(int):
            gt_pos[n] = xy[gt[:, 0] == n]

    premieres = [args.png] if args.png is not None else range(args.debut, args.debut + args.images)
    capture = None
    if args.avec_video:
        capture = cv2.VideoCapture(str(args.st / "clips" / f"{args.match}.mp4"))
        capture.set(cv2.CAP_PROP_POS_FRAMES, premieres[0])
    base = args.sortie or args.positions.with_name(f"{args.match}_mini_carte")
    ecrivain = None
    traces = {}
    for n in premieres:
        carte = fond.copy()
        ici = pos[pos[:, 0] == n]
        rates = []
        for g in gt_pos.get(n, []):  # joueur annoté sans piste à moins de 1,5 m : croix rouge
            if np.isnan(g[0]):
                continue
            d = np.hypot(ici[:, 2] - g[0], ici[:, 3] - g[1]) if len(ici) else np.array([np.inf])
            if np.nanmin(d) > 1.5:
                rates.append(g)
        for _, ident, x, y in ici:
            traces.setdefault(int(ident), []).append((n, x, y))
        for ident, t in list(traces.items()):
            t[:] = [q for q in t if n - q[0] <= 50]
            if len(t) > 1:
                cv2.polylines(carte, [np.int32([p(x, y) for _, x, y in t])], False, teinte(ident), 3)
        for _, ident, x, y in ici:
            if np.isnan(x):
                continue
            c, r = teinte(ident), args.taille_points
            ecrit, bord = contraste(c)
            cv2.circle(carte, p(x, y), r, c, -1)
            cv2.circle(carte, p(x, y), r, bord, 2)
            texte = str(int(ident))
            (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(carte, texte, (p(x, y)[0] - tw // 2, p(x, y)[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, ecrit, 1, cv2.LINE_AA)  # numéro écrit dans le point
        for g in rates:  # croix rouge, dessinée après les joueurs pour rester visible
            croix(carte, p(*g), args.taille_points)
        nb = len(rates)
        titre = f"image {n}  |  {len(ici)} joueurs suivis" + (
            f"  |  {nb} joueur{'s' if nb > 1 else ''} non suivi{'s' if nb > 1 else ''}" if args.annotations else "")
        cv2.putText(carte, titre, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if args.annotations:  # légende dans une bande sous le terrain (ne cache aucun joueur)
            bande = np.full((34, carte.shape[1], 3), (25, 25, 25), np.uint8)
            cv2.circle(bande, (20, 17), 9, (180, 200, 120), -1)
            cv2.circle(bande, (20, 17), 9, (230, 230, 230), 2)
            cv2.putText(bande, "joueur suivi (numero de piste)", (36, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            croix(bande, (330, 17), 9)
            cv2.putText(bande, "joueur rate (annote, mais pas suivi)", (348, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            carte = np.vstack([carte, bande])
        if legende_eq:  # couleurs des équipes et des gardiens
            bande = np.full((34, carte.shape[1], 3), (25, 25, 25), np.uint8)
            x0 = 20
            for libelle, c in legende_eq.items():
                cv2.circle(bande, (x0, 17), 9, c, -1)
                cv2.circle(bande, (x0, 17), 9, (230, 230, 230), 1)
                cv2.putText(bande, libelle, (x0 + 16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
                x0 += 40 + 9 * len(libelle)
            carte = np.vstack([carte, bande])
        vue = carte
        if capture is not None:
            ok, image = capture.read()
            if not ok:
                break
            h = int(image.shape[0] * carte.shape[1] / image.shape[1])
            vue = np.vstack([cv2.resize(image, (carte.shape[1], h)), carte])
        if args.png is not None:
            chemin = base.with_name(base.name + f"_{n}.png")
            cv2.imwrite(str(chemin), vue)
            print(f"[OK] image : {chemin}")
            return
        if ecrivain is None:
            chemin = base.with_suffix(".mp4")
            ecrivain = cv2.VideoWriter(str(chemin), cv2.VideoWriter_fourcc(*"mp4v"), 25, (vue.shape[1], vue.shape[0]))
        ecrivain.write(vue)
    if capture is not None:
        capture.release()
    if ecrivain:
        ecrivain.release()
        print(f"[OK] vidéo : {base.with_suffix('.mp4')}")


if __name__ == "__main__":
    main()
