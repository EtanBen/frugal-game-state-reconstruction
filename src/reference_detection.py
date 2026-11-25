r"""Mesure de la détection sur les extraits SoccerTrack v2 (étape 1 du pipeline, et toutes ses variantes).

Pour chaque match du jeu choisi (validation par défaut) :
  1. détection sur une image par seconde (240 images par extrait), avec src/detection.py :
     tuiles placées par la calibration, réseau ONNX, fusion, filtre hors terrain ;
  2. comparaison aux 22 joueurs annotés ;
  3. résumé par match, puis par jeu de matchs (comptes cumulés, pas des moyennes de matchs).

Deux passes par image (option A, 24 nov.) :
Détection : src/detection.py, avec la fusion des jonctions de tuiles (--fusion-ios 0.7 ; 0 = sans).
  - passe 1, au seuil d'utilisation (--conf 0.25), chronométrée : rappel, précision, temps ;
  - passe 2, au seuil très bas (--conf-ap 0.001), non chronométrée : AP50 sur toute la courbe
    rappel / précision, comme dans les articles. Le temps n'est donc jamais faussé par le seuil bas.

Mesures :
  - rappel     : part des joueurs annotés retrouvés (IoU >= 0,5 ; et 0,3 en version souple) ;
  - précision  : part des détections gardées qui correspondent à un joueur annoté
                 (arbitres non annotés : la précision du modèle COCO est sous-estimée) ;
  - ap50       : AP à IoU 0,5 calculée à seuil très bas (passe 2) ;
    ap50_au_seuil : AP calculée au-dessus de --conf (comme la référence du 19 nov., pour comparer) ;
  - coût       : ms par image (médiane), secondes de calcul par minute de vidéo, pic de RAM.
Chaque ligne du CSV garde la configuration complète (modèle, seuils, marges, commit git).

Utilisation (Docker, console cmd, depuis le dossier du dépôt, sur une seule ligne) :
    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py --modele models/yolov8n_soccertrack.onnx
Options : --jeu entrainement|validation|test|tous · --matchs 117093 · --controle · --conf-ap 0 (une seule passe)
Le jeu de test reste verrouillé jusqu'à la fin du projet : ne lancer --jeu test qu'une fois tout figé.
"""

import argparse
import csv
import os
try:
    import resource  # Linux seulement (Docker) ; absent sous Windows
except ImportError:
    resource = None
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from calibration import charger_calibration
from detection import JEU_DU_MATCH, JEUX, DetecteurTerrain, commit_git, matchs_du_jeu
from test_panorama import iou


def apparier(gt, det, scores, seuil):
    """Appariement par score décroissant : renvoie, pour chaque détection, True si elle retrouve un joueur."""
    ok = np.zeros(len(det), dtype=bool)
    if len(gt) == 0 or len(det) == 0:
        return ok
    m = iou(gt, det)
    libre = np.ones(len(gt), dtype=bool)
    for j in np.argsort(-scores):
        candidats = np.where(libre & (m[:, j] >= seuil))[0]
        if len(candidats):
            i = candidats[np.argmax(m[candidats, j])]
            libre[i] = False
            ok[j] = True
    return ok


def ap(scores, vrais, nb_gt):
    """Précision moyenne (interpolation sur tous les points)."""
    if nb_gt == 0 or len(scores) == 0:
        return 0.0
    ordre = np.argsort(-scores)
    tp = np.cumsum(vrais[ordre])
    fp = np.cumsum(~vrais[ordre])
    rappel = tp / nb_gt
    precision = tp / (tp + fp)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    r = np.concatenate([[0], rappel])
    return float(np.sum((r[1:] - r[:-1]) * precision))


def controle(image, calib, tuiles, taille, gt, det, garde, chemin):
    """Image de contrôle : zone du terrain (vert), tuiles (bleu), joueurs annotés (blanc),
    détections gardées (rouge) et écartées hors terrain (gris)."""
    copie = (image * 0.6).astype(np.uint8)
    masque, xs, ys = calib.masque_terrain(marge=0.0, pas=8)
    contour = cv2.resize(masque.astype(np.uint8) * 255, (len(xs) * 8, len(ys) * 8),
                         interpolation=cv2.INTER_NEAREST)[:image.shape[0], :image.shape[1]]
    cnts, _ = cv2.findContours(contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(copie, cnts, -1, (0, 255, 0), 3)
    for x0, y0 in tuiles:
        cv2.rectangle(copie, (x0, y0), (x0 + taille, y0 + taille), (255, 128, 0), 3)
    for b in gt:
        cv2.rectangle(copie, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (255, 255, 255), 2)
    for b, g in zip(det, garde):
        couleur = (0, 0, 255) if g else (128, 128, 128)
        cv2.rectangle(copie, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), couleur, 2)
    cv2.imwrite(str(chemin), copie, [cv2.IMWRITE_JPEG_QUALITY, 85])


def evaluer_match(match, args):
    calib = charger_calibration(args.calibrations, match)
    det = DetecteurTerrain(args.modele, calib, args.threads, args.chevauchement, args.marge_tuiles,
                           args.marge_haut, args.marge_bas, args.marge_terrain, args.iou_nms,
                           fusion_ios=args.fusion_ios)
    gt_brut = np.loadtxt(args.st / f"{match}.txt", delimiter=",")
    capture = cv2.VideoCapture(str(args.st / "clips" / f"{match}.mp4"))
    if not capture.isOpened():
        raise FileNotFoundError(args.st / "clips" / f"{match}.mp4")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    pas = max(int(round(fps / args.images_par_seconde)), 1)
    image_controle = (total // pas) // 2
    deux_passes = 0 < args.conf_ap < args.conf

    temps, nb_gt, nb_det_brut = [], 0, 0
    scores1, vrais50, vrais30, scores_ap, vrais_ap = [], [], [], [], []
    numero, traitees = 0, 0
    while numero < total:
        if numero % pas:
            ok = capture.grab()
        else:
            ok, image = capture.read()
        if not ok:
            break
        if numero % pas == 0:
            g = gt_brut[gt_brut[:, 0] == numero]
            gt = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
            if traitees == 0:
                det.detecter(image, args.conf)  # chauffe (première inférence plus lente)
            # passe 1 : seuil d'utilisation, chronométrée
            debut = time.perf_counter()
            boites, scores, toutes, garde = det.detecter(image, args.conf, avec_ecartees=True)
            temps.append((time.perf_counter() - debut) * 1000)
            if args.controle and traitees == image_controle:
                controle(image, calib, det.tuiles, det.taille, gt, toutes, garde,
                         args.sortie / f"controle_{match}_{args.modele.stem}.jpg")
            nb_det_brut += len(toutes)
            nb_gt += len(gt)
            scores1.append(scores)
            vrais50.append(apparier(gt, boites, scores, 0.5))
            vrais30.append(apparier(gt, boites, scores, 0.3))
            # passe 2 : seuil très bas, non chronométrée, pour l'AP
            if deux_passes:
                b_ap, s_ap = det.detecter(image, args.conf_ap)
                scores_ap.append(s_ap)
                vrais_ap.append(apparier(gt, b_ap, s_ap, 0.5))
            traitees += 1
        numero += 1
    capture.release()

    cat = lambda listes, vide: np.concatenate(listes) if listes else vide
    s1, v50, v30 = cat(scores1, np.zeros(0)), cat(vrais50, np.zeros(0, bool)), cat(vrais30, np.zeros(0, bool))
    if not deux_passes:
        scores_ap, vrais_ap = scores1, vrais50
    return {"match": match, "jeu": JEU_DU_MATCH.get(match, "?"), "images": traitees, "fps": fps,
            "taille_image": f"{calib.largeur}x{calib.hauteur}", "tuiles": len(det.tuiles),
            "nb_gt": nb_gt, "nb_det_brut": nb_det_brut, "scores1": s1, "v50": v50, "v30": v30,
            "scores_ap": cat(scores_ap, np.zeros(0)), "v_ap": cat(vrais_ap, np.zeros(0, bool)), "temps": temps}


def resumer(parts, niveau, nom_match, jeu, args, commit):
    """Une ligne du CSV à partir d'un ou plusieurs matchs : comptes cumulés sur toutes les images."""
    cat = lambda cle: np.concatenate([p[cle] for p in parts])
    v50, v30, s1 = cat("v50"), cat("v30"), cat("scores1")
    nb_gt = sum(p["nb_gt"] for p in parts)
    images = sum(p["images"] for p in parts)
    temps = [t for p in parts for t in p["temps"]]
    med = statistics.median(temps)
    fps = parts[0]["fps"]
    tailles = sorted({p["taille_image"] for p in parts})
    tuiles = sorted({p["tuiles"] for p in parts})
    return {
        "date": datetime.now().isoformat(timespec="seconds"), "niveau": niveau, "jeu": jeu,
        "match": nom_match, "modele": args.modele.name, "images": images,
        "taille_image": " ".join(tailles), "tuiles": " ".join(map(str, tuiles)),
        "rappel_50": round(v50.sum() / max(nb_gt, 1), 4),
        "precision_50": round(v50.sum() / max(len(v50), 1), 4),
        "rappel_30": round(v30.sum() / max(nb_gt, 1), 4),
        "ap50": round(ap(cat("scores_ap"), cat("v_ap"), nb_gt), 4),
        "ap50_au_seuil": round(ap(s1, v50, nb_gt), 4),
        "det_par_image_avant_filtre": round(sum(p["nb_det_brut"] for p in parts) / max(images, 1), 1),
        "det_par_image_apres_filtre": round(len(v50) / max(images, 1), 1),
        "ms_par_image_med": round(med, 1),
        "ms_par_image_p90": round(float(np.percentile(temps, 90)), 1),
        "s_calcul_par_min_video": round(med / 1000 * fps * 60, 1),
        "ram_pic_mo": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0) if resource else "",
        "threads": args.threads or os.cpu_count(),
        "conf": args.conf, "conf_ap": args.conf_ap if 0 < args.conf_ap < args.conf else "",
        "iou_nms": args.iou_nms, "fusion_ios": args.fusion_ios, "images_par_seconde": args.images_par_seconde,
        "chevauchement": args.chevauchement, "marge_haut": args.marge_haut, "marge_bas": args.marge_bas,
        "marge_tuiles_m": args.marge_tuiles, "marge_terrain_m": args.marge_terrain, "commit": commit,
    }


def afficher(r):
    print(f"{r['match']:24s} {r['tuiles']:>6s} {r['rappel_50']:9.1%} {r['precision_50']:12.1%} "
          f"{r['ap50']:6.3f} {r['ap50_au_seuil']:9.3f} {r['rappel_30']:9.1%} "
          f"{r['det_par_image_avant_filtre']:6.1f} -> {r['det_par_image_apres_filtre']:4.1f} "
          f"{r['ms_par_image_med']:7.0f} {r['s_calcul_par_min_video']:6.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--st", type=Path, default=Path("/app/st"), help="dossier mot/ de SoccerTrack v2")
    parser.add_argument("--calibrations", type=Path, default=Path("calibrations"))
    parser.add_argument("--modele", type=Path, default=Path("models/yolov8n_fp32.onnx"))
    parser.add_argument("--jeu", choices=["entrainement", "validation", "test", "tous"], default="validation")
    parser.add_argument("--matchs", nargs="+", help="remplace --jeu par une liste de matchs")
    parser.add_argument("--images-par-seconde", type=float, default=1.0)
    parser.add_argument("--conf", type=float, default=0.25, help="seuil de score d'utilisation (passe 1)")
    parser.add_argument("--conf-ap", type=float, default=0.001, help="seuil très bas pour l'AP (passe 2) ; 0 = une passe")
    parser.add_argument("--iou-nms", type=float, default=0.45)
    parser.add_argument("--commit", default=None,
                        help="commit du code mesuré (donné par mesurer.bat / generer.bat, avec +modifs si le code "
                             "n'est pas commité) ; par défaut lu dans .git, sans voir les modifications")
    parser.add_argument("--fusion-ios", type=float, default=0.7,
                        help="jonctions des tuiles : seuil d'IoS (0 = désactivé, comme avant le 24 nov.)")
    parser.add_argument("--chevauchement", type=int, default=64, help="recouvrement des tuiles (px)")
    parser.add_argument("--marge-tuiles", type=float, default=0.0, help="marge autour du terrain pour les tuiles (m)")
    parser.add_argument("--marge-haut", type=int, default=40, help="marge au-dessus du terrain pour les tuiles (px)")
    parser.add_argument("--marge-bas", type=int, default=40, help="marge sous le terrain pour les tuiles (px)")
    parser.add_argument("--marge-terrain", type=float, default=3.0, help="marge pour garder une détection (m)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--sortie", type=Path, default=Path("results/detection"))
    parser.add_argument("--controle", action="store_true", help="enregistre une image de contrôle par match")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)
    matchs = args.matchs or matchs_du_jeu(args.jeu)
    commit = args.commit or commit_git(".")
    chemin_csv = args.sortie / "mesures_detection.csv"

    print(f"Modèle {args.modele.name}, matchs {' '.join(matchs)}, commit {commit}")
    print(f"{'match':24s} {'tuiles':>6s} {'rappel50':>9s} {'précision50':>12s} {'AP50':>6s} {'AP50seuil':>9s} "
          f"{'rappel30':>9s} {'det/img':>14s} {'ms/img':>7s} {'s/min':>6s}")
    parts, lignes = [], []
    for m in matchs:
        p = evaluer_match(m, args)
        parts.append(p)
        r = resumer([p], "match", m, p["jeu"], args, commit)
        lignes.append(r)
        afficher(r)
    for jeu in JEUX:
        du_jeu = [p for p in parts if p["jeu"] == jeu]
        if len(du_jeu) > 1:
            r = resumer(du_jeu, "jeu", f"{jeu} ({len(du_jeu)} matchs)", jeu, args, commit)
            lignes.append(r)
            afficher(r)

    champs = list(lignes[0])
    anciennes = []
    if chemin_csv.exists():
        with chemin_csv.open(newline="", encoding="utf-8") as f:
            lecteur = csv.DictReader(f)
            if lecteur.fieldnames != champs:  # colonnes ajoutées depuis : on réécrit le fichier entier
                anciennes = list(lecteur)
                champs += [c for c in (lecteur.fieldnames or []) if c not in champs]
    if anciennes or not chemin_csv.exists():
        with chemin_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=champs, restval="")
            w.writeheader()
            w.writerows(anciennes)
    with chemin_csv.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=champs, restval="").writerows(lignes)
    print(f"Résultats ajoutés dans {chemin_csv}")


if __name__ == "__main__":
    main()
