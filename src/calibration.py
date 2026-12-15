"""Module de calibration du pipeline (numpy seulement, utilisable dans le Docker d'exécution).

Charge une calibration enregistrée par scripts/sauver_calibration.py et fournit :
  - vers_terrain(pixels)        : pixels de l'image brute -> positions sur le terrain (m) ;
  - dans_terrain(pixels, marge) : le pixel tombe-t-il sur le terrain (à "marge" mètres près) ?
  - masque_terrain(...)         : grille des pixels qui correspondent au terrain ;
  - placement_tuiles(...)       : où placer les tuiles du détecteur pour couvrir le terrain.

Formule appliquée à chaque pixel (une formule par point, pas de remappage de l'image) :
  (x, y) = (pixel - centre) / s,  r^2 = x^2 + y^2
  facteur = 1 + k1 r^2 + k2 r^4 + k3 r^6
  dx = 2 p1 x y + p2 (r^2 + 2 x^2) ;  dy = p1 (r^2 + 2 y^2) + 2 p2 x y
  pixel corrigé = centre + s (x facteur + dx, y facteur + dy)
  terrain = G appliquée au pixel corrigé (homographie, coordonnées homogènes)
  puis, si la calibration en contient une, correction souple (15 déc.) : terrain += spline en plaque mince
  ajustée sur les résidus des points annotés (scripts/calibration_souple.py, scripts/sauver_calibration.py)
"""

import json
from pathlib import Path

import numpy as np

LONGUEUR, LARGEUR = 105.0, 68.0  # dimensions du terrain (m), origine au coin


def correction_souple(points, centres, poids, affine):
    """Spline en plaque mince : déplacement (m) à ajouter aux positions (N, 2) sur le terrain."""
    r = np.linalg.norm(points[:, None, :] - centres[None, :, :], axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        noyau = np.nan_to_num(r * r * np.log(r))
    return noyau @ poids + np.column_stack([np.ones(len(points)), points]) @ affine


class Calibration:
    def __init__(self, donnees: dict):
        d = donnees["distorsion"]
        self.k1, self.k2, self.k3 = d["k1"], d["k2"], d["k3"]
        self.p1, self.p2 = d["p1"], d["p2"]
        self.centre = np.array([d["cx"], d["cy"]])
        self.s = d["s"]
        self.G = np.array(donnees["G_image_corrigee_vers_terrain"])
        self.signe_w = donnees["signe_w_terrain"]
        self.largeur, self.hauteur = donnees["taille_image"]
        self.match = donnees["match"]
        souple = donnees.get("correction_souple")
        self.souple = None if souple is None else (np.array(souple["centres"]), np.array(souple["poids"]),
                                                  np.array(souple["affine"]))

    @classmethod
    def charger(cls, chemin):
        with open(chemin, encoding="utf-8") as f:
            return cls(json.load(f))

    def corriger(self, pixels):
        x, y = ((np.asarray(pixels, dtype=float) - self.centre) / self.s).T
        r2 = x * x + y * y
        facteur = 1 + self.k1 * r2 + self.k2 * r2**2 + self.k3 * r2**3
        dx = 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        dy = self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return self.centre + self.s * np.column_stack([x * facteur + dx, y * facteur + dy])

    def vers_terrain(self, pixels):
        """Renvoie (positions (N, 2) en mètres, valides (N,) booléen).
        Un pixel non valide est "derrière" la caméra pour l'homographie (ciel, tribunes lointaines)."""
        corr = self.corriger(pixels)
        h = np.column_stack([corr, np.ones(len(corr))]) @ self.G.T
        valides = np.sign(h[:, 2]) == self.signe_w
        with np.errstate(divide="ignore", invalid="ignore"):
            pos = h[:, :2] / h[:, 2:3]
        if self.souple is not None and len(pos):
            ok = np.isfinite(pos).all(axis=1)
            pos[ok] += correction_souple(pos[ok], *self.souple)
        return pos, valides

    def dans_terrain(self, pixels, marge=3.0):
        pos, valides = self.vers_terrain(pixels)
        return (valides & (pos[:, 0] >= -marge) & (pos[:, 0] <= LONGUEUR + marge)
                & (pos[:, 1] >= -marge) & (pos[:, 1] <= LARGEUR + marge))

    def masque_terrain(self, marge=5.0, pas=8):
        """Grille booléenne (une case tous les 'pas' pixels) : True si la case est sur le terrain."""
        xs = np.arange(0, self.largeur, pas)
        ys = np.arange(0, self.hauteur, pas)
        gx, gy = np.meshgrid(xs, ys)
        dedans = self.dans_terrain(np.column_stack([gx.ravel(), gy.ravel()]), marge)
        return dedans.reshape(gy.shape), xs, ys

    def placement_tuiles(self, taille=640, chevauchement=64, marge=0.0, marge_haut=40, marge_bas=40, pas=8):
        """Coins haut-gauche (x, y) des tuiles qui couvrent le terrain.
        Les colonnes de tuiles suivent la largeur du terrain ; dans chaque colonne, les tuiles
        couvrent la hauteur du terrain à cet endroit, plus 'marge_haut' pixels au-dessus
        (le corps d'un joueur dépasse au-dessus de ses pieds) et 'marge_bas' en dessous.
        Les marges sont en pixels plutôt qu'en mètres : au premier plan, 1 m vaut près de 40 px,
        et une marge en mètres y ajouterait vite une rangée de tuiles entière."""
        masque, xs, ys = self.masque_terrain(marge, pas)
        colonnes = np.where(masque.any(axis=0))[0]
        if len(colonnes) == 0:
            return []
        x_min, x_max = xs[colonnes[0]], min(xs[colonnes[-1]] + pas, self.largeur)
        tuiles = []
        for x0 in _departs(x_min, x_max, taille, chevauchement, self.largeur):
            dans_col = (xs >= x0) & (xs < x0 + taille)
            lignes = np.where(masque[:, dans_col].any(axis=1))[0]
            if len(lignes) == 0:
                continue
            y_min = max(ys[lignes[0]] - marge_haut, 0)
            y_max = min(ys[lignes[-1]] + pas + marge_bas, self.hauteur)
            for y0 in _departs(y_min, y_max, taille, chevauchement, self.hauteur):
                tuiles.append((int(x0), int(y0)))
        return sorted(set(tuiles), key=lambda t: (t[0], t[1]))


def _departs(debut, fin, taille, chevauchement, limite):
    """Départs de tuiles de 'taille' pixels couvrant [debut, fin], sans sortir de [0, limite].
    Si la zone dépasse la taille d'une tuile de moins que le chevauchement, une seule tuile
    centrée suffit (on perd quelques pixels de marge plutôt que d'ajouter une tuile presque vide)."""
    if fin - debut <= taille + chevauchement:
        centre = int(round((debut + fin - taille) / 2))
        return [min(max(centre, 0), limite - taille)]
    pas = taille - chevauchement
    departs = list(range(int(debut), int(max(fin - taille, debut)) + 1, pas))
    if departs[-1] + taille < fin:
        departs.append(int(fin - taille))
    return sorted({min(max(d, 0), limite - taille) for d in departs})


def charger_calibration(dossier, match):
    return Calibration.charger(Path(dossier) / f"{match}.json")
