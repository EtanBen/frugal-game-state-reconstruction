r"""Suivi multi-joueurs (ByteTrack simplifié : Kalman + algorithme hongrois) et vidéo annotée.

Deux sources de boîtes :
  gt   : vérité terrain SoccerTrack v2 (détecteur parfait), avec option de bruit et de pertes
  yolo : YOLO par tuiles (même code que test_panorama.py)
Le pas temporel --k ne détecte qu'une image sur k : entre deux, les pistes sont seulement prédites.

Utilisation (dans le conteneur) :
    python src/track.py --video st/clips/117093.mp4 --gt st/117093.txt --source gt --images 250
    python src/track.py --video st/clips/117093.mp4 --gt st/117093.txt --source gt --k 5 --bruit 2 --perte 0.1
    python src/track.py --video st/clips/117093.mp4 --source yolo --images 125
Résultat : results/suivi_<source>_k<k>.mp4
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from kalman import KalmanBox, cxcyah_to_xyxy, xyxy_to_cxcyah
from test_panorama import iou


class Piste:
    def __init__(self, kf, boite, ident, classe=-1):
        self.mean, self.cov = kf.initiate(xyxy_to_cxcyah(boite))
        self.id, self.perdue, self.trace = ident, 0, []
        self.classe = classe   # 2*équipe + gardien (A=0, B=1), -1 si inconnue

    def boite(self):
        return cxcyah_to_xyxy(self.mean)


class ByteTrack:
    def __init__(self, seuil_haut=0.5, seuil_bas=0.1, iou_min=0.2, max_perdue=50, expansion=0.0):
        self.kf, self.pistes, self.suivant, self.expansion = KalmanBox(), [], 1, expansion
        self.seuil_haut, self.seuil_bas, self.iou_min, self.max_perdue = seuil_haut, seuil_bas, iou_min, max_perdue

    def _associer(self, pistes, boites, iou_min, classes):
        """Algorithme hongrois sur 1 - IoU. Renvoie paires, pistes libres, détections libres.
        Une piste et une détection d'équipes connues et différentes ne peuvent pas être associées."""
        if not pistes or len(boites) == 0:
            return [], pistes, list(range(len(boites)))
        e = self.expansion
        m = iou(elargir(np.array([p.boite() for p in pistes]), e), elargir(boites, e))
        eq_p = np.array([p.classe // 2 for p in pistes])[:, None]
        eq_d = (classes // 2)[None, :]
        m[(eq_p >= 0) & (eq_d >= 0) & (eq_p != eq_d)] = 0
        lignes, cols = linear_sum_assignment(-m)
        paires = [(pistes[i], j) for i, j in zip(lignes, cols) if m[i, j] >= iou_min]
        prises_p = {id(p) for p, _ in paires}
        prises_d = {j for _, j in paires}
        return (paires, [p for p in pistes if id(p) not in prises_p],
                [j for j in range(len(boites)) if j not in prises_d])

    def etape(self, boites=None, scores=None, classes=None):
        """Une image : prédiction, puis association si des détections sont fournies (sinon image sautée)."""
        for p in self.pistes:
            p.mean, p.cov = self.kf.predict(p.mean, p.cov)
            p.mean[3] = max(p.mean[3], 1.0)
        if boites is not None:
            hautes, basses = scores >= self.seuil_haut, (scores >= self.seuil_bas) & (scores < self.seuil_haut)
            if classes is None:
                classes = np.full(len(boites), -1)
            bh, bb, ch, cb = boites[hautes], boites[basses], classes[hautes], classes[basses]
            # 1) détections sûres avec toutes les pistes
            paires, restantes, libres = self._associer(self.pistes, bh, self.iou_min, ch)
            # 2) détections peu sûres avec les pistes restées seules
            paires2, perdues, _ = self._associer(restantes, bb, 0.5, cb)
            for p, j in paires:
                p.mean, p.cov = self.kf.update(p.mean, p.cov, xyxy_to_cxcyah(bh[j])); p.perdue = 0
            for p, j in paires2:
                p.mean, p.cov = self.kf.update(p.mean, p.cov, xyxy_to_cxcyah(bb[j])); p.perdue = 0
            for p in perdues:
                p.perdue += 1
            # 3) nouvelles pistes pour les détections sûres non associées
            for j in libres:
                self.pistes.append(Piste(self.kf, bh[j], self.suivant, ch[j])); self.suivant += 1
        self.pistes = [p for p in self.pistes if p.perdue <= self.max_perdue]
        for p in self.pistes:
            b = p.boite()
            p.trace = (p.trace + [((b[0] + b[2]) / 2, b[3])])[-50:]   # pieds du joueur
        return [p for p in self.pistes if p.perdue == 0]


def elargir(b, e):
    """Agrandit les boîtes de e fois leur taille de chaque côté (IoU étendu, idée de Deep-EIoU) :
    deux petites boîtes éloignées de quelques pixels gardent un recouvrement non nul."""
    w, h = (b[:, 2] - b[:, 0])[:, None], (b[:, 3] - b[:, 1])[:, None]
    return b + e * np.hstack([-w, -h, w, h])


COULEURS = {0: (255, 255, 255), 1: (150, 150, 150), 2: (200, 80, 0), 3: (255, 200, 120)}

def couleur(p):
    if p.classe in COULEURS:
        return COULEURS[p.classe]
    rng = np.random.default_rng(p.id)
    return tuple(int(c) for c in rng.integers(60, 256, 3))


def lire_equipes(chemin):
    """CSV 'numero;equipe;gardien' (séparateur ; ou ,) -> {identifiant: 2*équipe + gardien}."""
    texte = chemin.read_text(encoding="utf-8-sig").replace(",", ";").splitlines()
    classes = {}
    for ligne in texte[1:]:
        champs = [c.strip() for c in ligne.split(";")]
        if len(champs) >= 2 and champs[0]:
            gardien = len(champs) > 2 and champs[2] == "1"
            classes[int(champs[0])] = 2 * (champs[1].upper() == "B") + gardien
    return classes


def dessiner(image, pistes, bandeau):
    for p in pistes:
        x1, y1, x2, y2 = map(int, p.boite())
        c = couleur(p)
        cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
        cv2.putText(image, str(p.id), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
        if len(p.trace) > 1:
            cv2.polylines(image, [np.int32(p.trace)], False, c, 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(image, bandeau, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description="Suivi ByteTrack simplifié + vidéo annotée")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gt", type=Path, help="annotations MOT (obligatoire avec --source gt)")
    parser.add_argument("--source", choices=["gt", "yolo"], default="gt")
    parser.add_argument("--images", type=int, default=250, help="nombre d'images traitées depuis le début")
    parser.add_argument("--k", type=int, default=1, help="on ne détecte qu'une image sur k")
    parser.add_argument("--bruit", type=float, default=0.0, help="gt : bruit gaussien sur les boîtes (px)")
    parser.add_argument("--perte", type=float, default=0.0, help="gt : probabilité de rater un joueur")
    parser.add_argument("--equipes", type=Path, help="gt : CSV numero;equipe;gardien")
    parser.add_argument("--memoire", type=float, default=5.0,
                        help="secondes pendant lesquelles un joueur sans boîte est gardé avant d'être oublié")
    parser.add_argument("--expansion" , type=float, default=0.6, help="IoU étendu : agrandissement des boîtes")
    parser.add_argument("--modele", type=Path, default=Path("models/yolov8n_fp32.onnx"))
    parser.add_argument("--bande", type=int, nargs=4, default=[80, 720, 256, 3840])
    parser.add_argument("--largeur", type=int, default=2048, help="largeur de la vidéo de sortie")
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    if args.source == "gt":
        if args.gt is None:
            raise SystemExit("--gt est obligatoire avec --source gt")
        gt = np.loadtxt(args.gt, delimiter=",")
        equipes = lire_equipes(args.equipes) if args.equipes else {}
    else:
        from test_panorama import Detecteur, detecter_tuiles
        detecteur = Detecteur(args.modele, 0)

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    args.outdir.mkdir(parents=True, exist_ok=True)
    sortie = args.outdir / f"suivi_{args.video.stem}_{args.source}_k{args.k}.mp4"
    ecrivain = None
    suivi = ByteTrack(expansion=args.expansion, max_perdue=int(args.memoire * fps))
    temps = []

    for n in range(args.images):
        ok, image = capture.read()
        if not ok:
            break
        boites = scores = classes = None
        if n % args.k == 0:
            if args.source == "gt":
                g = gt[gt[:, 0] == n]
                boites = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
                classes = np.array([equipes.get(int(i), -1) for i in g[:, 1]], dtype=int)
                garde = rng.random(len(boites)) >= args.perte
                boites, classes = boites[garde], classes[garde]
                boites = boites + rng.normal(0, args.bruit, boites.shape)
                scores = np.ones(len(boites))
            else:
                boites, scores = detecter_tuiles(detecteur, image, args.bande, 0.1, 0.45)
        t0 = time.perf_counter()
        pistes = suivi.etape(boites, scores, classes)
        temps.append((time.perf_counter() - t0) * 1000)

        bandeau = (f"{args.source} | image {n} | k={args.k} | {len(pistes)} joueurs suivis | "
                   f"{suivi.suivant - 1} identifiants crees")
        image = dessiner(image, pistes, bandeau)
        h = int(image.shape[0] * args.largeur / image.shape[1])
        image = cv2.resize(image, (args.largeur, h))
        if ecrivain is None:
            ecrivain = cv2.VideoWriter(str(sortie), cv2.VideoWriter_fourcc(*"mp4v"), fps, (args.largeur, h))
        ecrivain.write(image)
        if n % 25 == 0:
            print(f"image {n}/{args.images} : {len(pistes)} joueurs suivis, {suivi.suivant - 1} identifiants")
    capture.release()
    if ecrivain:
        ecrivain.release()

    print(f"\nIdentifiants créés : {suivi.suivant - 1} (idéal : 22 avec la vérité terrain)")
    print(f"Coût du suivi seul : {np.median(temps):.2f} ms/image (médiane)")
    print(f"[OK] vidéo : {sortie}")


if __name__ == "__main__":
    main()
