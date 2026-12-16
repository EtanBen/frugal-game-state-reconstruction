r"""Premier test sur un panorama SoccerTrack v2 (4096x1080) : combien des 22 joueurs
YOLO retrouve-t-il, et à quel coût, selon la façon de découper l'image ?

Trois modes comparés sur les mêmes images :
  entier640  : image entière réduite en 640 (modèle 640)
  entier1280 : image entière réduite en 1280 (modèle 1280)
  tuiles     : on garde seulement la bande du terrain (caméra fixe, réglée une fois),
               découpée en tuiles 640x640 qui se chevauchent (modèle 640)

Mesures par mode : rappel (part des 22 joueurs annotés retrouvés), détections en trop
(arbitres, public, faux positifs : non annotés, donc pas forcément des erreurs),
temps de calcul médian par image, secondes de calcul par minute de vidéo.

Utilisation (dans le conteneur) :
    python src/test_panorama.py --video st/clips/117093.mp4 --gt st/117093.txt
Options : --images 30 (nombre d'images testées), --bande 80 720 256 3840 (y0 y1 x0 x1)
"""

import argparse
import os
import csv
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from detect import pretraiter

CLASSE_PERSONNE = 0


def boites_personnes(sortie, echelle, gauche, haut, seuil):
    """Sortie brute YOLOv8 -> boîtes (x1, y1, x2, y2) et scores, dans l'image donnée au modèle."""
    candidats = sortie[0].T
    scores = candidats[:, 4 + CLASSE_PERSONNE]
    garde = scores >= seuil
    candidats, scores = candidats[garde], scores[garde]
    cx, cy, w, h = candidats[:, 0], candidats[:, 1], candidats[:, 2], candidats[:, 3]
    x1 = (cx - w / 2 - gauche) / echelle
    y1 = (cy - h / 2 - haut) / echelle
    x2 = (cx + w / 2 - gauche) / echelle
    y2 = (cy + h / 2 - haut) / echelle
    return np.stack([x1, y1, x2, y2], axis=1), scores


def nms(boites, scores, seuil, seuil_nms):
    if len(scores) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    xywh = np.stack([boites[:, 0], boites[:, 1], boites[:, 2] - boites[:, 0],
                     boites[:, 3] - boites[:, 1]], axis=1)
    idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), seuil, seuil_nms)).flatten().astype(int)
    return boites[idx], scores[idx]


class Detecteur:
    def __init__(self, chemin_modele: Path, threads: int):
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        if os.environ.get("PER_ORT_SANS_ATTENTE") == "1":  # voir src/apparence_onnx.py
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(chemin_modele), options,
                                            providers=["CPUExecutionProvider"])
        self.entree = self.session.get_inputs()[0]
        self.taille = self.entree.shape[2]

    def detecter(self, image, seuil):
        tenseur, echelle, gauche, haut = pretraiter(image, self.taille, self.taille)
        sortie = self.session.run(None, {self.entree.name: tenseur})[0]
        return boites_personnes(sortie, echelle, gauche, haut, seuil)


def positions_tuiles(debut, fin, taille, chevauchement):
    """Départs des tuiles pour couvrir [debut, fin] avec des tuiles de 'taille' pixels."""
    pas = taille - chevauchement
    departs = list(range(debut, max(fin - taille, debut) + 1, pas))
    if departs[-1] + taille < fin:
        departs.append(fin - taille)
    return departs


def detecter_tuiles(detecteur, image, bande, seuil, seuil_nms, chevauchement=64):
    y0, y1, x0, x1 = bande
    t = detecteur.taille
    toutes_boites, tous_scores = [], []
    for ys in positions_tuiles(y0, y1, t, chevauchement):
        for xs in positions_tuiles(x0, x1, t, chevauchement):
            tuile = image[ys:ys + t, xs:xs + t]
            boites, scores = detecteur.detecter(tuile, seuil)
            boites = boites + np.array([xs, ys, xs, ys])
            toutes_boites.append(boites)
            tous_scores.append(scores)
    boites = np.concatenate(toutes_boites) if toutes_boites else np.zeros((0, 4))
    scores = np.concatenate(tous_scores) if tous_scores else np.zeros(0)
    return nms(boites, scores, seuil, seuil_nms)


def iou(a, b):
    """IoU entre chaque boîte de a (n,4) et de b (m,4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aire_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    aire_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aire_a[:, None] + aire_b[None, :] - inter + 1e-9)


def apparier(gt, det, seuil_iou):
    """Appariement glouton : nombre de joueurs annotés retrouvés."""
    if len(gt) == 0 or len(det) == 0:
        return 0
    m = iou(gt, det)
    trouves = 0
    while True:
        i, j = np.unravel_index(np.argmax(m), m.shape)
        if m[i, j] < seuil_iou:
            break
        trouves += 1
        m[i, :] = -1
        m[:, j] = -1
    return trouves


def dessiner(image, gt, det, nom):
    copie = image.copy()
    for x1, y1, x2, y2 in gt:
        cv2.rectangle(copie, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
    for x1, y1, x2, y2 in det:
        cv2.rectangle(copie, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    cv2.putText(copie, f"{nom} : vert = verite terrain, rouge = YOLO", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4, cv2.LINE_AA)
    return copie


def main() -> None:
    parser = argparse.ArgumentParser(description="Test YOLO sur panorama SoccerTrack v2")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--modele640", type=Path, default=Path("models/yolov8n_fp32.onnx"))
    parser.add_argument("--modele1280", type=Path, default=Path("models/yolov8n_1280_fp32.onnx"))
    parser.add_argument("--images", type=int, default=30, help="images testées, réparties sur le clip")
    parser.add_argument("--bande", type=int, nargs=4, default=[80, 720, 256, 3840],
                        metavar=("Y0", "Y1", "X0", "X1"), help="zone du terrain gardée en mode tuiles")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-nms", type=float, default=0.45)
    parser.add_argument("--iou-match", type=float, default=0.3, help="IoU minimal pour compter un joueur retrouvé")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    gt_brut = np.loadtxt(args.gt, delimiter=",")
    capture = cv2.VideoCapture(str(args.video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    numeros = np.linspace(0, total - 1, args.images).astype(int)

    det640 = Detecteur(args.modele640, args.threads)
    det1280 = Detecteur(args.modele1280, args.threads)
    modes = {
        "entier640": lambda img: nms(*det640.detecter(img, args.conf), args.conf, args.iou_nms),
        "entier1280": lambda img: nms(*det1280.detecter(img, args.conf), args.conf, args.iou_nms),
        "tuiles": lambda img: detecter_tuiles(det640, img, args.bande, args.conf, args.iou_nms),
    }
    stats = {m: {"temps": [], "trouves": 0, "annotes": 0, "en_trop": 0} for m in modes}

    args.outdir.mkdir(parents=True, exist_ok=True)
    for k, numero in enumerate(numeros):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(numero))
        ok, image = capture.read()
        if not ok:
            continue
        g = gt_brut[gt_brut[:, 0] == numero]
        gt = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
        for nom, fonction in modes.items():
            if k == 0:
                fonction(image)  # chauffe
            debut = time.perf_counter()
            det, _ = fonction(image)
            stats[nom]["temps"].append((time.perf_counter() - debut) * 1000)
            trouves = apparier(gt, det, args.iou_match)
            stats[nom]["trouves"] += trouves
            stats[nom]["annotes"] += len(gt)
            stats[nom]["en_trop"] += len(det) - trouves
            if k == len(numeros) // 2:
                cv2.imwrite(str(args.outdir / f"panorama_{nom}.jpg"), dessiner(image, gt, det, nom))
        print(f"image {k + 1}/{len(numeros)} (numero {numero})")
    capture.release()

    print(f"\n{'mode':12s} {'rappel':>8s} {'en trop/img':>12s} {'ms/img':>8s} {'s calcul/min video':>20s}")
    lignes = []
    for nom, s in stats.items():
        n = len(s["temps"])
        med = statistics.median(s["temps"])
        ligne = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "video": args.video.name, "mode": nom, "images": n,
            "rappel": round(s["trouves"] / max(s["annotes"], 1), 3),
            "en_trop_par_image": round(s["en_trop"] / max(n, 1), 1),
            "ms_par_image_med": round(med, 1),
            "s_calcul_par_min_video": round(med / 1000 * fps * 60, 1),
            "bande": " ".join(map(str, args.bande)) if nom == "tuiles" else "",
        }
        lignes.append(ligne)
        print(f"{nom:12s} {ligne['rappel']:8.1%} {ligne['en_trop_par_image']:12.1f} "
              f"{ligne['ms_par_image_med']:8.0f} {ligne['s_calcul_par_min_video']:20.0f}")

    sortie_csv = args.outdir / "panorama.csv"
    nouveau = not sortie_csv.exists()
    with sortie_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0]))
        if nouveau:
            writer.writeheader()
        writer.writerows(lignes)
    print(f"\n[OK] résultats ajoutés dans {sortie_csv}, images annotées dans {args.outdir}/panorama_*.jpg")


if __name__ == "__main__":
    main()
