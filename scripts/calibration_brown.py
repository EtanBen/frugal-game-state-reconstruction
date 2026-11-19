r"""
Étape 4, piste B : la méthode prévue dans le DoW (section 5.3), version séquentielle.

  1. Distorsion : polynôme de Brown-Conrady autour d'un centre (cx, cy) estimé. On cherche les
     coefficients qui rendent alignés, après correction, les points annotés situés sur une même
     droite du terrain (critère de rectitude, esprit Devernay et Faugeras). Cette étape n'utilise
     PAS les positions terrain des points, seulement le fait qu'ils sont alignés.
  2. Homographie H (terrain -> image corrigée) par DLT, avec ou sans RANSAC.
  3. Affinage de H : OpenCV affine H en minimisant l'erreur de reprojection en pixels
     (algorithme de Levenberg-Marquardt), ce que prévoit le DoW.

Modèles de distorsion disponibles (--modele) :
  k1k2      : radial, 2 coefficients (modèle du DoW)
  k1k2k3    : radial, 3 coefficients
  k1k2p     : radial 2 coefficients + 2 coefficients tangentiels (p1, p2)
  k1k2k3p   : radial 3 coefficients + tangentiels, les "5 coefficients" (k1, k2, p1, p2, k3) d'OpenCV
  k1k2k3p1  : radial 3 coefficients + p1 seul (décalage surtout vertical, croissant vers les bords)

Sens "correction" (seul sens retenu) : le polynôme envoie le pixel brut d vers le pixel corrigé u.
Avec (x, y) = (d - c) / s et r^2 = x^2 + y^2 (s = demi-largeur de l'image) :
  radial      = 1 + k1 r^2 + k2 r^4 + k3 r^6
  tangentiel  : dx = 2 p1 x y + p2 (r^2 + 2 x^2) ;  dy = p1 (r^2 + 2 y^2) + 2 p2 x y
  u = c + s (x radial + dx, y radial + dy)
Le sens "distorsion" (polynôme inversé par itérations) n'existe que pour les modèles radiaux ;
il a été écarté sur 117093 (polynôme non inversible vers les bords).

Option --affinage conjoint : après les étapes 1 à 3, on réajuste ENSEMBLE les coefficients de
distorsion, le centre et l'homographie pour minimiser directement l'erreur de position sur le
terrain, en mètres, des points connus (moindres carrés, scipy). Point de départ : la solution
séquentielle. Aucun coût en plus au moment de traiter la vidéo (même formule, autres valeurs).

Évaluation : erreur terrain en mètres en laissant chaque point de côté.

Utilisation (depuis la racine du dossier PER) :
    python frugal-game-state-reconstruction\scripts\calibration_brown.py --match 117093
    python frugal-game-state-reconstruction\scripts\calibration_brown.py --match tous --modele k1k2k3p --homographie tous
"""

import argparse
import csv

import cv2
import numpy as np
from scipy.optimize import least_squares

from calibration_reference import MATCHS, SORTIE, charger_points, taille_image

SEUIL_RANSAC = 3.0  # pixels, valeur du code officiel (configs/default_config.yaml)

# Ordre des paramètres : k1, k2, k3, p1, p2, cx, cy
NOMS = ["k1", "k2", "k3", "p1", "p2", "cx", "cy"]
MODELES = {
    "k1k2":    [True, True, False, False, False, True, True],
    "k1k2k3":  [True, True, True, False, False, True, True],
    "k1k2p":   [True, True, False, True, True, True, True],
    "k1k2k3p": [True, True, True, True, True, True, True],
    "k1k2k3p1": [True, True, True, True, False, True, True],
}


# ---------------------------------------------------------------- modèle de distorsion
def corriger(pixels, params, s, sens="correction"):
    """Pixel brut -> pixel corrigé (sans distorsion). params = [k1, k2, k3, p1, p2, cx, cy]."""
    k1, k2, k3, p1, p2, cx, cy = params
    c = np.array([cx, cy])
    x, y = ((pixels - c) / s).T
    r2 = x**2 + y**2
    if sens == "correction":
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
        dy = p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
        return c + s * np.column_stack([x * radial + dx, y * radial + dy])
    # sens "distorsion" (radial seulement) : on cherche ru tel que ru (1 + k1 ru^2 + ...) = r (Newton)
    r = np.sqrt(r2)
    ru = r.copy()
    for _ in range(30):
        f = ru * (1 + k1 * ru**2 + k2 * ru**4 + k3 * ru**6) - r
        df = 1 + 3 * k1 * ru**2 + 5 * k2 * ru**4 + 7 * k3 * ru**6
        ru = ru - f / np.where(np.abs(df) < 1e-9, 1e-9, df)
    facteur = np.where(r > 1e-12, ru / np.maximum(r, 1e-12), 1.0)
    return c + s * np.column_stack([x, y]) * facteur[:, None]


# ---------------------------------------------------------------- critère de rectitude
def lignes_du_terrain(terrain, garder=None, minimum=3):
    """Groupes d'indices de points ayant le même x ou le même y sur le terrain."""
    if garder is None:
        garder = np.ones(len(terrain), bool)
    groupes = []
    for axe in (0, 1):
        for valeur in np.unique(terrain[garder, axe]):
            idx = np.where(garder & np.isclose(terrain[:, axe], valeur))[0]
            if len(idx) >= minimum:
                groupes.append(idx)
    return groupes


def distances_aux_droites(points, groupes):
    """Distances orthogonales de chaque point à la meilleure droite de son groupe."""
    res = []
    for idx in groupes:
        p = points[idx]
        centre = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - centre)
        res.append((p - centre) @ vt[1])
    return np.concatenate(res)


def etalement(points):
    return np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))


def estimer_distorsion(image, groupes, taille, sens="correction", modele="k1k2"):
    """Étape 1 : coefficients qui rendent les droites du terrain droites.
    Les écarts sont remis à l'échelle de l'image brute (division par l'étalement des points
    corrigés) : sinon, une correction qui écrase tous les points en un seul endroit
    rendrait les écarts nuls et "gagnerait" (piège signalé par les auteurs de SoccerTrack v2)."""
    largeur, hauteur = taille
    s = largeur / 2
    libres = np.array(MODELES[modele])
    utiles = np.unique(np.concatenate(groupes))
    e0 = etalement(image[utiles])
    complet = np.array([0, 0, 0, 0, 0, largeur / 2, hauteur / 2], dtype=float)

    def residus(x):
        params = complet.copy()
        params[libres] = x
        corr = corriger(image, params, s, sens)
        return distances_aux_droites(corr, groupes) * e0 / etalement(corr[utiles])

    bas = np.array([-2, -2, -2, -0.5, -0.5, 0.25 * largeur, -hauteur])
    haut = np.array([2, 2, 2, 0.5, 0.5, 0.75 * largeur, 2 * hauteur])
    echelle = np.array([0.1, 0.1, 0.1, 0.01, 0.01, 100, 100])
    sol = least_squares(residus, complet[libres], bounds=(bas[libres], haut[libres]),
                        x_scale=echelle[libres])
    params = complet.copy()
    params[libres] = sol.x
    return params, s


# ---------------------------------------------------------------- homographie
def estimer_homographie(terrain, corriges, methode="tous"):
    """Étapes 2 et 3 : H terrain -> image corrigée, puis affinage Levenberg-Marquardt.
    methode "ransac" : DLT + RANSAC (seuil 3 px), affinage sur les points gardés ;
    methode "tous"   : DLT sur tous les points (pas de tri), affinage sur tous les points."""
    src, dst = terrain.reshape(-1, 1, 2), corriges.reshape(-1, 1, 2)
    if methode == "ransac":
        H, masque = cv2.findHomography(src, dst, cv2.RANSAC, SEUIL_RANSAC)
        return H, int(masque.sum())
    H, _ = cv2.findHomography(src, dst, 0)
    return H, len(terrain)


def vers_terrain(pixels, params, s, sens, H):
    corr = corriger(pixels, params, s, sens)
    return cv2.perspectiveTransform(corr.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)


# ---------------------------------------------------------------- affinage conjoint
def appliquer_G(points, G):
    """Applique l'homographie G (image corrigée -> terrain) à des points (N, 2)."""
    h = np.column_stack([points, np.ones(len(points))]) @ G.T
    return h[:, :2] / h[:, 2:3]


def affiner_conjoint(image, terrain, params, s, H, modele):
    """Réajuste ensemble distorsion + centre + homographie pour minimiser l'erreur terrain (m).
    On optimise G = H^-1 (image corrigée -> terrain), normalisée par G[2,2] = 1 (8 inconnues)."""
    libres = np.array(MODELES[modele])
    G = np.linalg.inv(H)
    G = G / G[2, 2]

    def decoder(x):
        p = params.copy()
        p[libres] = x[:libres.sum()]
        Gx = np.append(x[libres.sum():], 1.0).reshape(3, 3)
        return p, Gx

    def residus(x):
        p, Gx = decoder(x)
        return (appliquer_G(corriger(image, p, s), Gx) - terrain).ravel()

    depart = np.concatenate([params[libres], G.ravel()[:8]])
    sol = least_squares(residus, depart, x_scale="jac", max_nfev=2000)
    p, Gx = decoder(sol.x)
    return p, np.linalg.inv(Gx)


# ---------------------------------------------------------------- évaluation
def evaluer(match, sens, methode, modele, affinage="aucun"):
    terrain, image, _ = charger_points(match)
    taille = taille_image(match)
    groupes = lignes_du_terrain(terrain)

    params, s = estimer_distorsion(image, groupes, taille, sens, modele)
    corr = corriger(image, params, s, sens)
    utiles = np.unique(np.concatenate(groupes))
    rect_avant = np.sqrt(np.mean(distances_aux_droites(image, groupes) ** 2))
    rect_apres = np.sqrt(np.mean(distances_aux_droites(corr, groupes) ** 2)) \
        * etalement(image[utiles]) / etalement(corr[utiles])
    rapport_etalement = etalement(corr[utiles]) / etalement(image[utiles])
    H, inliers = estimer_homographie(terrain, corr, methode)
    if affinage == "conjoint":
        params, H = affiner_conjoint(image, terrain, params, s, H, modele)
        corr = corriger(image, params, s, sens)
        rect_apres = np.sqrt(np.mean(distances_aux_droites(corr, groupes) ** 2)) \
            * etalement(image[utiles]) / etalement(corr[utiles])
        rapport_etalement = etalement(corr[utiles]) / etalement(image[utiles])
    err_app = np.linalg.norm(vers_terrain(image, params, s, sens, H) - terrain, axis=1)

    err_loo = []
    for i in range(len(terrain)):
        garde = np.arange(len(terrain)) != i
        g = lignes_du_terrain(terrain, garde)
        p_i, s_i = estimer_distorsion(image, g, taille, sens, modele)
        H_i, _ = estimer_homographie(terrain[garde], corriger(image[garde], p_i, s_i, sens), methode)
        if affinage == "conjoint":
            p_i, H_i = affiner_conjoint(image[garde], terrain[garde], p_i, s_i, H_i, modele)
        err_loo.append(np.linalg.norm(vers_terrain(image[i:i+1], p_i, s_i, sens, H_i)[0] - terrain[i]))
    err_loo = np.array(err_loo)

    sortie = {"match": match, "modele": modele, "sens": sens, "homographie": methode, "affinage": affinage}
    sortie.update({n: v for n, v in zip(NOMS, params)})
    sortie.update({"rectitude_avant_px": rect_avant, "rectitude_apres_px": rect_apres,
                   "rapport_etalement": rapport_etalement, "inliers_ransac": inliers,
                   "app_moy_m": err_app.mean(), "app_max_m": err_app.max(),
                   "loo_moy_m": err_loo.mean(), "loo_med_m": np.median(err_loo),
                   "loo_max_m": err_loo.max()})
    return sortie


def main():
    parser = argparse.ArgumentParser(description="Piste B : Brown + rectitude + homographie")
    parser.add_argument("--match", default="117093", help='un identifiant de match, ou "tous"')
    parser.add_argument("--modele", default="k1k2", choices=list(MODELES) + ["tous"])
    parser.add_argument("--sens", default="correction", choices=["correction", "distorsion"])
    parser.add_argument("--homographie", default="tous", choices=["ransac", "tous", "les2"])
    parser.add_argument("--affinage", default="aucun", choices=["aucun", "conjoint"])
    args = parser.parse_args()
    matchs = MATCHS if args.match == "tous" else [args.match]
    modeles = list(MODELES) if args.modele == "tous" else [args.modele]
    methodes = ("ransac", "tous") if args.homographie == "les2" else (args.homographie,)
    SORTIE.mkdir(parents=True, exist_ok=True)

    resultats = []
    print(f"{'match':7s} {'modèle':8s} {'H':6s} {'k1':>6s} {'k2':>6s} {'k3':>6s} {'p1':>7s} {'p2':>7s} "
          f"{'cx':>5s} {'cy':>5s} | {'rect. px':>12s} | {'app moy':>7s} | {'LOO moy':>7s} {'méd':>5s} {'max':>5s} (m)")
    for m in matchs:
        for modele in modeles:
            for methode in methodes:
                r = evaluer(m, args.sens, methode, modele, args.affinage)
                resultats.append(r)
                print(f"{m:7s} {modele:8s} {methode:6s} {r['k1']:+6.3f} {r['k2']:+6.3f} {r['k3']:+6.3f} "
                      f"{r['p1']:+7.4f} {r['p2']:+7.4f} {r['cx']:5.0f} {r['cy']:5.0f} | "
                      f"{r['rectitude_avant_px']:5.1f} -> {r['rectitude_apres_px']:4.1f} | {r['app_moy_m']:7.2f} | "
                      f"{r['loo_moy_m']:7.2f} {r['loo_med_m']:5.2f} {r['loo_max_m']:5.2f}")

    suffixe = f"{args.modele}_{args.homographie}" + ("_conjoint" if args.affinage == "conjoint" else "")
    nom = f"brown_{suffixe}_tous.csv" if args.match == "tous" else f"{args.match}_brown_{suffixe}.csv"
    with open(SORTIE / nom, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultats[0].keys()))
        w.writeheader()
        w.writerows(resultats)
    print(f"\nRésultats enregistrés dans {SORTIE / nom}")


if __name__ == "__main__":
    main()
