r"""Détecte les personnes sur une image avec un YOLO exporté en ONNX, et dessine les boîtes.

Utilisation (dans le conteneur, depuis le dossier du dépôt) :
    python src/detect.py --model models/yolov8n_fp32.onnx --video data/clip.mp4 --frame 300
    python src/detect.py --model models/yolov8n_fp32.onnx --image data/mon_image.jpg

Résultat : une image annotée dans results/ (nom affiché à la fin), avec le nombre de
personnes détectées et le temps de calcul de chaque étape.

Le modèle COCO détecte 80 classes, on ne garde ici que la classe 0 : "person"
(joueurs, arbitres, public, tout ce qui ressemble à une personne).
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSE_PERSONNE = 0


def letterbox(image: np.ndarray, hauteur: int, largeur: int):
    """Redimensionne en gardant les proportions, puis complète avec des bandes grises.

    Renvoie l'image carrée, l'échelle utilisée et le décalage (gauche, haut) des bandes,
    nécessaires pour replacer ensuite les boîtes dans l'image d'origine.
    """
    h, w = image.shape[:2]
    echelle = min(hauteur / h, largeur / w)
    nh, nw = round(h * echelle), round(w * echelle)
    redimensionnee = cv2.resize(image, (nw, nh))
    haut = (hauteur - nh) // 2
    gauche = (largeur - nw) // 2
    canevas = np.full((hauteur, largeur, 3), 114, dtype=np.uint8)
    canevas[haut : haut + nh, gauche : gauche + nw] = redimensionnee
    return canevas, echelle, gauche, haut


def pretraiter(image: np.ndarray, hauteur: int, largeur: int):
    canevas, echelle, gauche, haut = letterbox(image, hauteur, largeur)
    rgb = cv2.cvtColor(canevas, cv2.COLOR_BGR2RGB)
    tenseur = rgb.astype(np.float32) / 255.0
    tenseur = np.ascontiguousarray(tenseur.transpose(2, 0, 1)[None])
    return tenseur, echelle, gauche, haut


def decoder(sortie, echelle, gauche, haut, largeur_img, hauteur_img, seuil, seuil_nms):
    """Transforme la sortie brute de YOLOv8 en liste de boîtes (x1, y1, x2, y2, score).

    La sortie a la forme (1, 4 + nb_classes, nb_candidats) : pour chaque candidat,
    le centre et la taille de la boîte, puis un score par classe.
    """
    candidats = sortie[0].T
    scores = candidats[:, 4 + CLASSE_PERSONNE]
    garde = scores >= seuil
    candidats, scores = candidats[garde], scores[garde]
    if len(scores) == 0:
        return []

    cx, cy, w, h = candidats[:, 0], candidats[:, 1], candidats[:, 2], candidats[:, 3]
    # Retour dans les coordonnées de l'image d'origine (on retire les bandes, on remet à l'échelle).
    x1 = np.clip((cx - w / 2 - gauche) / echelle, 0, largeur_img - 1)
    y1 = np.clip((cy - h / 2 - haut) / echelle, 0, hauteur_img - 1)
    x2 = np.clip((cx + w / 2 - gauche) / echelle, 0, largeur_img - 1)
    y2 = np.clip((cy + h / 2 - haut) / echelle, 0, hauteur_img - 1)

    # NMS : parmi plusieurs boîtes qui se chevauchent sur la même personne, on garde la meilleure.
    boites_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    indices = cv2.dnn.NMSBoxes(boites_xywh.tolist(), scores.tolist(), seuil, seuil_nms)
    indices = np.array(indices).flatten().astype(int)
    return [(x1[i], y1[i], x2[i], y2[i], float(scores[i])) for i in indices]


def lire_image(args) -> tuple[np.ndarray, str]:
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            raise SystemExit(f"Image illisible : {args.image}")
        return image, args.image.stem
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Vidéo illisible : {args.video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    numero = args.frame if args.frame is not None else total // 2
    capture.set(cv2.CAP_PROP_POS_FRAMES, numero)
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"Impossible de lire l'image {numero} (la vidéo en compte {total})")
    return image, f"{args.video.stem}_{numero}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Détection de personnes (YOLO ONNX)")
    parser.add_argument("--model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="une image .jpg ou .png")
    source.add_argument("--video", type=Path, help="une vidéo dont on extrait une image")
    parser.add_argument("--frame", type=int, default=None, help="numéro de l'image (défaut : milieu)")
    parser.add_argument("--conf", type=float, default=0.25, help="score minimal pour garder une boîte")
    parser.add_argument("--iou", type=float, default=0.45, help="seuil de chevauchement du NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="utilisé si l'entrée est dynamique")
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    entree = session.get_inputs()[0]
    forme = entree.shape
    hauteur = forme[2] if isinstance(forme[2], int) else args.imgsz
    largeur = forme[3] if isinstance(forme[3], int) else args.imgsz

    image, nom = lire_image(args)
    hauteur_img, largeur_img = image.shape[:2]

    # Une passe de chauffe : la toute première exécution est toujours plus lente.
    tenseur, echelle, gauche, haut = pretraiter(image, hauteur, largeur)
    session.run(None, {entree.name: tenseur})

    t0 = time.perf_counter()
    tenseur, echelle, gauche, haut = pretraiter(image, hauteur, largeur)
    t1 = time.perf_counter()
    sortie = session.run(None, {entree.name: tenseur})[0]
    t2 = time.perf_counter()
    boites = decoder(sortie, echelle, gauche, haut, largeur_img, hauteur_img, args.conf, args.iou)
    t3 = time.perf_counter()

    for x1, y1, x2, y2, score in boites:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, (0, 220, 0), 2)
        cv2.putText(image, f"{score:.2f}", (p1[0], max(p1[1] - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)

    ms = [(t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000]
    bandeau = (f"{len(boites)} personnes | pre {ms[0]:.0f} ms | modele {ms[1]:.0f} ms | "
               f"post {ms[2]:.0f} ms | total {sum(ms):.0f} ms")
    cv2.rectangle(image, (0, 0), (largeur_img, 38), (0, 0, 0), -1)
    cv2.putText(image, bandeau, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)

    args.outdir.mkdir(parents=True, exist_ok=True)
    sortie_image = args.outdir / f"detection_{nom}.jpg"
    cv2.imwrite(str(sortie_image), image)

    print(bandeau)
    if boites:
        hauteurs = [y2 - y1 for _, y1, _, y2, _ in boites]
        print(f"Hauteur médiane des boîtes : {np.median(hauteurs):.0f} pixels "
              f"(image de {largeur_img}x{hauteur_img})")
    print(f"[OK] image annotée : {sortie_image}")


if __name__ == "__main__":
    main()
