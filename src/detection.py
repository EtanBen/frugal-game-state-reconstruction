r"""Détection des joueurs sur une image panoramique : bloc 1 du pipeline.

Un seul code de détection, utilisé partout (mesures, génération des détections pour le suivi,
suivi en direct, démonstrateur) :

  1. la calibration du match place les tuiles 640x640 sur le terrain (recouvrement 64 px,
     40 px de marge au-dessus et en dessous) ;
  2. le réseau ONNX (YOLOv8n COCO ou affiné) tourne sur chaque tuile ;
  3. les boîtes des tuiles sont remises dans l'image complète et fusionnées (NMS) ;
  4. les détections dont les pieds tombent à plus de 3 m du terrain sont écartées.

    image ──> tuiles ──> réseau ──> fusion (NMS) ──> filtre du terrain ──> boîtes + scores

Utilisation :
    from calibration import charger_calibration
    from detection import DetecteurTerrain
    det = DetecteurTerrain("models/yolov8n_soccertrack.onnx", charger_calibration("calibrations", "117093"))
    boites, scores = det.detecter(image, conf=0.25)      # boîtes (x1, y1, x2, y2) en pixels de l'image

Format des fichiers de détections (un par match, une ligne par boîte, comme les annotations MOT) :
    image, -1, x, y, w, h, score, -1, -1, -1
    image numérotée à partir de 0 ; x, y = coin haut gauche ; pixels de l'image complète.
Lecture : lire_detections(chemin) -> {image: (boites x1y1x2y2, scores)}.
"""

from pathlib import Path

import numpy as np

from test_panorama import Detecteur, nms


class DetecteurTerrain:
    """Détecteur par tuiles placées sur le terrain d'un match, avec filtre hors terrain."""

    def __init__(self, modele, calib, threads=0, chevauchement=64, marge_tuiles=0.0,
                 marge_haut=40, marge_bas=40, marge_terrain=3.0, iou_nms=0.45, max_par_tuile=300):
        self.reseau = Detecteur(Path(modele), threads)
        self.calib = calib
        self.taille = self.reseau.taille
        self.tuiles = calib.placement_tuiles(self.taille, chevauchement, marge_tuiles, marge_haut, marge_bas)
        self.marge_terrain, self.iou_nms, self.max_par_tuile = marge_terrain, iou_nms, max_par_tuile

    def detecter_brut(self, image, conf):
        """Tuiles + réseau + fusion, sans le filtre du terrain."""
        t = self.taille
        boites, scores = [], []
        for x0, y0 in self.tuiles:
            b, s = self.reseau.detecter(image[y0:y0 + t, x0:x0 + t], conf)
            if len(s) > self.max_par_tuile:  # comme max_det d'Ultralytics : utile seulement à seuil très bas
                garde = np.argsort(-s)[:self.max_par_tuile]
                b, s = b[garde], s[garde]
            boites.append(b + np.array([x0, y0, x0, y0]))
            scores.append(s)
        boites = np.concatenate(boites) if boites else np.zeros((0, 4))
        scores = np.concatenate(scores) if scores else np.zeros(0)
        return nms(boites, scores, conf, self.iou_nms)

    def sur_terrain(self, boites):
        """Masque des boîtes dont les pieds (milieu du bas) sont à moins de marge_terrain mètres du terrain."""
        if len(boites) == 0:
            return np.zeros(0, dtype=bool)
        pieds = np.column_stack([(boites[:, 0] + boites[:, 2]) / 2, boites[:, 3]])
        return self.calib.dans_terrain(pieds, self.marge_terrain)

    def detecter(self, image, conf=0.25, avec_ecartees=False):
        """Pipeline complet. Renvoie (boites, scores) gardées ; avec_ecartees=True renvoie aussi
        toutes les boîtes avant filtre et le masque des gardées (pour les images de contrôle)."""
        boites, scores = self.detecter_brut(image, conf)
        garde = self.sur_terrain(boites)
        if avec_ecartees:
            return boites[garde], scores[garde], boites, garde
        return boites[garde], scores[garde]


def lignes_mot(numero, boites, scores):
    """Boîtes (x1, y1, x2, y2) d'une image -> lignes du fichier de détections."""
    return [f"{numero},-1,{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.4f},-1,-1,-1"
            for (x1, y1, x2, y2), s in zip(boites, scores)]


def lire_detections(chemin, conf=0.0):
    """Fichier de détections -> {numéro d'image: (boîtes x1y1x2y2, scores)}, boîtes de score >= conf.
    Une image sans aucune détection n'apparaît pas : utiliser .get(n, vide)."""
    donnees = np.loadtxt(chemin, delimiter=",", ndmin=2)
    donnees = donnees[donnees[:, 6] >= conf]
    resultat = {}
    for n in np.unique(donnees[:, 0]).astype(int):
        d = donnees[donnees[:, 0] == n]
        boites = np.stack([d[:, 2], d[:, 3], d[:, 2] + d[:, 4], d[:, 3] + d[:, 5]], axis=1)
        resultat[int(n)] = (boites, d[:, 6])
    return resultat


def commit_git(racine="."):
    """Identifiant court du commit courant, lu directement dans .git (git n'est pas installé dans Docker)."""
    git = Path(racine) / ".git"
    try:
        tete = (git / "HEAD").read_text().strip()
        if not tete.startswith("ref:"):
            return tete[:7]
        ref = tete.split(" ", 1)[1]
        fichier = git / ref
        if fichier.exists():
            return fichier.read_text().strip()[:7]
        for ligne in (git / "packed-refs").read_text().splitlines():
            if ligne.endswith(ref):
                return ligne.split()[0][:7]
    except OSError:
        pass
    return "inconnu"


JEUX = {
    "entrainement": ["117092", "118575", "118576", "118577", "118578", "128058"],
    "validation": ["117093", "132877"],
    "test": ["128057", "132831"],
}
JEU_DU_MATCH = {m: j for j, ms in JEUX.items() for m in ms}


def matchs_du_jeu(jeu):
    if jeu == "tous":
        return [m for ms in JEUX.values() for m in ms]
    return list(JEUX[jeu])
