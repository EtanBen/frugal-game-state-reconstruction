r"""Apparence (OSNet) avec onnxruntime, sans torch : même calcul que boxmot, utilisable dans Docker.

Pour chaque boîte : découpe (coordonnées arrondies, limitées à l'image), redimensionnement en 256 x 128
(bilinéaire), BGR -> RGB, /255, normalisation ImageNet, réseau, vecteur de 512 nombres normalisé (longueur 1).
Modèle : models/osnet_x1_0_soccertrack.onnx (scripts/exporter_osnet_onnx.py).
"""

import os
from pathlib import Path

import cv2
import numpy as np

MOY = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECT = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ApparenceONNX:
    def __init__(self, modele, threads=0, h=256, w=128):
        import onnxruntime as ort  # importé ici : seulement pour calculer
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        # Par défaut, les fils de calcul d'onnxruntime « attendent activement » quelques instants après chaque
        # calcul. Avec deux réseaux (détection + apparence) dans le même programme, chacun peut ralentir l'autre.
        # PER_ORT_SANS_ATTENTE=1 désactive cette attente (mesure du 16 déc.).
        if os.environ.get("PER_ORT_SANS_ATTENTE") == "1":
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(Path(modele)), options, providers=["CPUExecutionProvider"])
        self.entree = self.session.get_inputs()[0].name
        self.h, self.w = h, w

    def decoupes(self, image, boites):
        hi, wi = image.shape[:2]
        lot = np.empty((len(boites), 3, self.h, self.w), dtype=np.float32)
        for k, b in enumerate(np.round(np.asarray(boites)).astype(int)):
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(wi, b[2]), min(hi, b[3])
            morceau = image[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else np.zeros((self.h, self.w, 3), np.uint8)
            rgb = cv2.cvtColor(cv2.resize(morceau, (self.w, self.h), interpolation=cv2.INTER_LINEAR),
                               cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lot[k] = ((rgb - MOY) / ECT).transpose(2, 0, 1)
        return lot

    def calculer(self, image, boites):
        """image BGR, boîtes (N, 4) x1 y1 x2 y2 -> vecteurs (N, 512) normalisés."""
        if len(boites) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        v = self.session.run(None, {self.entree: self.decoupes(image, boites)})[0]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(n > 1e-12, n, 1.0)
