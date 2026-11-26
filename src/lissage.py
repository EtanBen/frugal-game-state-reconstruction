r"""Lissage temporel des positions en mètres, piste par piste.

Pourquoi : la position d'un joueur vient du bas de sa boîte, qui bouge d'un ou deux pixels d'une image
à l'autre. Au fond du terrain, un pixel vaut 15 à 20 cm : les positions tremblent, les traces de la
mini-carte font des zigzags et la distance parcourue est gonflée.

Comme le calcul se fait après coup (la nuit), on peut utiliser un lissage centré, qui regarde autant
les images passées que les images suivantes :
  moyenne   : moyenne glissante sur la fenêtre ;
  savgol    : filtre de Savitzky-Golay (ajuste un polynôme de degré 2 sur la fenêtre),
              qui suit mieux les changements de direction.
Chaque piste est lissée par morceaux continus (une interruption ne mélange pas deux passages).

Évaluation (--evaluer) : pour chaque image, on apparie nos boîtes aux boîtes annotées (IoU >= 0,5),
puis on compare la position lissée de la piste à la position annotée (pieds annotés projetés).
On affiche aussi la distance parcourue moyenne par joueur et par minute (repère : environ 100 à
130 m/min pour un joueur de champ sur un match).

Choix du 26 nov. (validation) : Savitzky-Golay sur 1 s, appliqué par track.py (--lissage 1.0).
Les annotations tremblent elles aussi (208 et 249 m/min par joueur, contre 100 à 130 m/min en réalité) :
on choisit donc le lissage sur l'écart aux annotations lissées et sur le réalisme de la distance parcourue.

Utilisation (console, depuis le dossier du dépôt) :
    python src/lissage.py --match 117093 --pistes results/suivi/fichier_k1 --evaluer
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from calibration import charger_calibration
from projection import apparier, lire_mot, projeter


def lisser_piste(images, xy, fenetre, methode):
    """Lisse une piste (images triées, positions (N, 2)) par morceaux d'images consécutives."""
    sortie = xy.copy()
    if fenetre <= 1 or len(images) < 3:
        return sortie
    coupures = np.where(np.diff(images) > 1)[0] + 1
    for morceau in np.split(np.arange(len(images)), coupures):
        if len(morceau) < 3:
            continue
        f = min(fenetre, len(morceau) - (1 - len(morceau) % 2))  # fenêtre impaire, pas plus longue que le morceau
        f = f if f % 2 else f - 1
        if f < 3:
            continue
        for c in (0, 1):
            v = xy[morceau, c]
            if methode == "savgol":
                sortie[morceau, c] = savgol_filter(v, f, 2, mode="interp")
            else:
                noyau = np.ones(f) / f
                plein = np.convolve(np.pad(v, f // 2, mode="edge"), noyau, mode="valid")
                sortie[morceau, c] = plein
    return sortie


def lisser(positions, fenetre, methode="savgol"):
    """positions : tableau (N, 4) image, id, x, y. Renvoie une copie lissée piste par piste."""
    sortie = positions.copy()
    for ident in np.unique(positions[:, 1]):
        idx = np.where(positions[:, 1] == ident)[0]
        idx = idx[np.argsort(positions[idx, 0])]
        ok = ~np.isnan(positions[idx, 2])
        idx = idx[ok]
        if len(idx):
            sortie[idx, 2:4] = lisser_piste(positions[idx, 0].astype(int), positions[idx, 2:4], fenetre, methode)
    return sortie


def distance_par_minute(positions, fps=25.0, min_images=250):
    """Distance moyenne parcourue par piste et par minute (pistes d'au moins 10 s)."""
    vitesses = []
    for ident in np.unique(positions[:, 1]):
        p = positions[positions[:, 1] == ident]
        p = p[np.argsort(p[:, 0])]
        p = p[~np.isnan(p[:, 2])]
        if len(p) < min_images:
            continue
        suite = np.diff(p[:, 0]) == 1
        pas = np.hypot(*np.diff(p[:, 2:4], axis=0).T)[suite]
        vitesses.append(pas.sum() / (suite.sum() / fps / 60))
    return float(np.mean(vitesses)) if vitesses else float("nan")


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", required=True)
    parser.add_argument("--pistes", type=Path, required=True, help="dossier de track.py (<match>.txt et _positions.csv)")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--evaluer", action="store_true")
    parser.add_argument("--fenetres", type=float, nargs="+", default=[0, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0],
                        help="fenêtres testées, en secondes")
    args = parser.parse_args()

    calib = charger_calibration(args.calibrations, args.match)
    pistes = lire_mot(args.pistes / f"{args.match}.txt")               # image, id, x1, y1, x2, y2, score
    pos = np.loadtxt(args.pistes / f"{args.match}_positions.csv", delimiter=",", skiprows=1, ndmin=2)
    gt = lire_mot(args.st / f"{args.match}.txt")
    gt_xy = projeter(calib, gt[:, 2:6])

    # appariement image par image : (index dans pos, index dans gt)
    cle = {(int(n), int(i)): k for k, (n, i, _, _) in enumerate(pos)}
    gt_pos = np.c_[gt[:, :2], gt_xy]
    paires = []
    for n in np.unique(pistes[:, 0]).astype(int):
        t = pistes[pistes[:, 0] == n]
        ig = np.where(gt[:, 0] == n)[0]
        if not len(ig):
            continue
        for i, j in apparier(gt[ig, 2:6], t[:, 2:6], np.ones(len(t))):
            k = cle.get((n, int(t[j, 1])))
            if k is not None:
                paires.append((k, ig[i]))
    paires = np.array(paires)
    # Les boîtes annotées tremblent elles aussi (distance annotée irréaliste) : on compare donc aussi
    # à une référence lissée (annotations lissées sur 1 s), plus proche de la vraie trajectoire.
    gt_lisse = lisser(gt_pos, 25, "savgol")
    print(f"{args.match} : {len(paires)} positions appariées aux annotations")
    print(f"distance annotée (référence) : {distance_par_minute(gt_pos):.0f} m/min par joueur ; "
          f"lissée 1 s : {distance_par_minute(lisser(gt_pos, 25)):.0f} m/min")
    print(f"{'méthode':8s} {'fenêtre':>8s} {'err. / annot.':>13s} {'err. / annot. lissées':>21s} {'90 %':>6s} {'distance':>9s}")
    for methode in ("moyenne", "savgol"):
        for s in args.fenetres:
            if s == 0 and methode == "savgol":
                continue
            f = int(round(s * 25)) | 1 if s > 0 else 1
            p = lisser(pos, f, methode) if s > 0 else pos
            k, g = paires[:, 0], paires[:, 1]
            e = np.hypot(p[k, 2] - gt_pos[g, 2], p[k, 3] - gt_pos[g, 3])
            el = np.hypot(p[k, 2] - gt_lisse[g, 2], p[k, 3] - gt_lisse[g, 3])
            e, el = e[~np.isnan(e)], el[~np.isnan(el)]
            nom = "brut" if s == 0 else methode
            print(f"{nom:8s} {s:7.1f}s {e.mean():12.3f}m {el.mean():20.3f}m {np.percentile(el, 90):5.2f}m "
                  f"{distance_par_minute(p):7.0f} m/min")


if __name__ == "__main__":
    main()
