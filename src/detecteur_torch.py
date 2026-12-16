r"""Détecteur YOLOv8 en PyTorch (fichier .pt d'Ultralytics), avec la même interface que test_panorama.Detecteur
(ONNX) : même prétraitement, même décodage de la sortie (1, 4 + classes, 8400). Sert à calculer les
détections sur GPU (Kaggle) avec un modèle trop lent pour le processeur du PC (YOLOv8m, 16 déc.).
DetecteurTerrain (src/detection.py) l'utilise automatiquement quand le modèle est un fichier .pt.
"""

from pathlib import Path

import numpy as np

from detect import pretraiter
from test_panorama import boites_personnes


class DetecteurTorch:
    def __init__(self, chemin_modele, taille=640):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.appareil = "cuda" if torch.cuda.is_available() else "cpu"
        self.modele = YOLO(str(Path(chemin_modele))).model.to(self.appareil).float().eval()
        self.taille = taille

    def detecter(self, image, seuil):
        tenseur, echelle, gauche, haut = pretraiter(image, self.taille, self.taille)
        with self.torch.no_grad():
            sortie = self.modele(self.torch.from_numpy(tenseur).to(self.appareil))
        sortie = (sortie[0] if isinstance(sortie, (list, tuple)) else sortie).float().cpu().numpy()
        return boites_personnes(sortie, echelle, gauche, haut, seuil)
