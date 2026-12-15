r"""Suivi multi-joueurs (ByteTrack simplifié : Kalman + algorithme hongrois), positions en mètres, vidéo annotée.

Sources de boîtes :
  fichier : fichier de détections (src/generer_detections.py), sans relancer le réseau : le plus rapide
            pour régler le suivi ;
  yolo    : détection en direct avec src/detection.py (tuiles placées par la calibration, fusion des
            jonctions, filtre hors terrain), comme dans le pipeline final ;
  gt      : vérité terrain SoccerTrack v2 (détecteur parfait), avec option de bruit et de pertes.
Le pas temporel --k ne détecte qu'une image sur k : entre deux, les pistes sont seulement prédites.
Réglages par défaut choisis le 14 déc. sur la validation (src/regler_suivi.py) : boîte détectée en sortie,
IoU étendu de 0,3 (HOTA 53,6 % -> 59,1 %, GS-HOTA 62,1 % -> 63,7 %).
Avec --apparences (src/generer_apparences.py, OSNet réentraîné sur nos matchs d'entraînement,
notebooks/reid_osnet_kaggle.ipynb) : poids de l'apparence 1,0, mémoire de l'apparence 0,95, IoU étendu 1,0
(validation, 15 déc. : HOTA 59,1 % -> 76,2 %, GS-HOTA 63,7 % -> 82,3 %) ; détections chevauchées
(IoU > 0,3 avec une autre) : poids de l'apparence 0,5 et pas de mise à jour de l'apparence de la piste
(HOTA 79,2 %, GS-HOTA 85,7 %). Recollage des pistes ensuite : src/recoller.py.

Sorties dans results/suivi/<source>_k<k>/ :
  <match>.txt            pistes au format MOT : image, id, x, y, w, h, -1, -1, -1, -1
                         (image à partir de 0, comme les annotations ; pixels de l'image complète)
  <match>_positions.csv  positions en mètres (src/projection.py), lissées dans le temps (--lissage, 1 s) :
                         image, id, x_m, y_m
  <match>_positions_brutes.csv  les mêmes, sans lissage
  <match>.mp4            vidéo annotée (si --video-sortie)
  <match>_apparences.npy apparence de chaque ligne de <match>.txt (avec --apparences ; zéros si la piste est
                         seulement prédite à cette image), lue par src/recoller.py
  <match>_config.json    réglages du suivi, nombre d'identifiants, commit (lu par src/evaluer_suivi.py)

Utilisation (console ou Docker, depuis le dossier du dépôt) :
    python src/track.py --match 117093 --source fichier --detections results/detections/yolov8n_soccertrack/117093.txt
    python src/track.py --match 117093 --source fichier --detections ... --k 5 --images 500 --video-sortie
    python src/track.py --match 117093 --source gt --k 5 --bruit 2 --perte 0.1
    python src/track.py --match 117093 --source yolo --modele models/yolov8n_soccertrack.onnx --images 125
--images 0 = tout l'extrait. Sans --video-sortie et sans --source yolo, la vidéo n'est pas lue (très rapide).
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from calibration import charger_calibration
from kalman import KalmanBox, cxcyah_to_xyxy, xyxy_to_cxcyah
from lissage import lisser
from projection import iou, projeter  # pas de test_panorama ici : onnxruntime seulement pour --source yolo


class Piste:
    def __init__(self, kf, boite, ident, classe=-1, apparence=None):
        self.mean, self.cov = kf.initiate(xyxy_to_cxcyah(boite))
        self.id, self.perdue, self.trace = ident, 0, []
        self.vue = 0           # numéro de la dernière image où la piste a été associée à une détection
        self.classe = classe   # 2*équipe + gardien (A=0, B=1), -1 si inconnue
        self.detectee = np.asarray(boite, dtype=float)  # dernière boîte détectée associée à la piste
        self.vecteur = apparence  # apparence de la dernière détection associée (pour le recollage)
        self.apparence = None if apparence is None else apparence / np.linalg.norm(apparence)

    def maj_apparence(self, vecteur, ema):
        """Apparence moyenne de la piste (moyenne glissante exponentielle, renormalisée)."""
        if vecteur is None:
            return
        v = vecteur / np.linalg.norm(vecteur)
        self.apparence = v if self.apparence is None else ema * self.apparence + (1 - ema) * v
        self.apparence /= np.linalg.norm(self.apparence)

    def boite(self):
        return cxcyah_to_xyxy(self.mean)


class ByteTrack:
    def __init__(self, seuil_haut=0.5, seuil_bas=0.1, iou_min=0.2, max_perdue=50, expansion=0.0, iou_min2=0.5,
                 poids_apparence=0.0, ema=0.9, chevauchement=0.0, poids_chevauche=0.5):
        self.kf, self.pistes, self.suivant, self.expansion = KalmanBox(), [], 1, expansion
        self.seuil_haut, self.seuil_bas, self.iou_min, self.max_perdue = seuil_haut, seuil_bas, iou_min, max_perdue
        self.iou_min2 = iou_min2  # 2e association (détections peu sûres) : plus exigeante
        self.poids_apparence, self.ema = poids_apparence, ema
        # Détection « chevauchée » : IoU > chevauchement avec une autre détection de la même image (0 = désactivé).
        # Sa découpe mélange deux joueurs : la position y reprend du poids (poids_chevauche au lieu de w) et elle
        # ne met pas à jour l'apparence moyenne de la piste (diagnostic du 15 déc. : clignotements A -> B -> A).
        self.chevauchement, self.poids_chevauche = chevauchement, poids_chevauche
        self.image = -1        # numéro de l'image courante (une par appel à etape, détectée ou non)

    def _associer(self, pistes, boites, iou_min, classes, apparences=None, chevauchees=None):
        """Algorithme hongrois. Renvoie paires, pistes libres, détections libres.
        Score d'une paire (piste, détection) : IoU étendu, ou, avec les apparences (étape 2, à la manière de
        Deep-EIoU) : (1 - w) x IoU étendu + w x similarité d'apparence (cosinus, ramené entre 0 et 1).
        Une paire n'est possible que si son IoU étendu atteint iou_min (on n'associe pas deux joueurs
        éloignés, même s'ils se ressemblent : les coéquipiers portent le même maillot).
        Une piste et une détection d'équipes connues et différentes ne peuvent pas être associées."""
        if not pistes or len(boites) == 0:
            return [], pistes, list(range(len(boites)))
        e = self.expansion
        m = iou(elargir(np.array([p.boite() for p in pistes]), e), elargir(boites, e))
        eq_p = np.array([p.classe // 2 for p in pistes])[:, None]
        eq_d = (classes // 2)[None, :]
        m[(eq_p >= 0) & (eq_d >= 0) & (eq_p != eq_d)] = 0
        score = m
        w = self.poids_apparence
        if w > 0 and apparences is not None:
            sim = np.clip(np.array([p.apparence if p.apparence is not None else np.zeros(apparences.shape[1])
                                    for p in pistes]) @ apparences.T, 0, 1)
            sans = np.array([p.apparence is None for p in pistes])
            sim[sans] = m[sans]  # piste sans apparence connue : IoU seul
            wj = np.full(len(boites), w)
            if chevauchees is not None:
                wj[chevauchees] = self.poids_chevauche
            score = np.where(m >= iou_min, (1 - wj[None, :]) * m + wj[None, :] * sim, 0)
        lignes, cols = linear_sum_assignment(-score)
        paires = [(pistes[i], j) for i, j in zip(lignes, cols) if m[i, j] >= iou_min]
        prises_p = {id(p) for p, _ in paires}
        prises_d = {j for _, j in paires}
        return (paires, [p for p in pistes if id(p) not in prises_p],
                [j for j in range(len(boites)) if j not in prises_d])

    def etape(self, boites=None, scores=None, classes=None, apparences=None):
        """Une image : prédiction, puis association si des détections sont fournies (sinon image sautée).
        max_perdue compte des IMAGES (pas des détections) : une piste non revue depuis plus de max_perdue
        images est oubliée, quel que soit k. Renvoie les pistes associées lors de la dernière détection."""
        self.image += 1
        for p in self.pistes:
            p.mean, p.cov = self.kf.predict(p.mean, p.cov)
            p.mean[3] = max(p.mean[3], 1.0)
        if boites is not None:
            hautes, basses = scores >= self.seuil_haut, (scores >= self.seuil_bas) & (scores < self.seuil_haut)
            if classes is None:
                classes = np.full(len(boites), -1)
            bh, bb, ch, cb = boites[hautes], boites[basses], classes[hautes], classes[basses]
            ah = apparences[hautes] if apparences is not None else None
            ab = apparences[basses] if apparences is not None else None
            chev = None
            if self.chevauchement > 0 and len(bh) > 1:
                recouv = iou(bh, bh)
                np.fill_diagonal(recouv, 0)
                chev = recouv.max(axis=1) > self.chevauchement
            # 1) détections sûres avec toutes les pistes (apparence utilisée si disponible)
            paires, restantes, libres = self._associer(self.pistes, bh, self.iou_min, ch, ah, chev)
            # 2) détections peu sûres avec les pistes restées seules
            paires2, perdues, _ = self._associer(restantes, bb, self.iou_min2, cb)
            for p, j in paires:
                p.mean, p.cov = self.kf.update(p.mean, p.cov, xyxy_to_cxcyah(bh[j])); p.perdue = 0; p.vue = self.image
                p.detectee = bh[j]
                p.vecteur = None if ah is None else ah[j]
                if ah is not None and (chev is None or not chev[j]):  # détections sûres et non chevauchées
                    p.maj_apparence(ah[j], self.ema)
            for p, j in paires2:
                p.mean, p.cov = self.kf.update(p.mean, p.cov, xyxy_to_cxcyah(bb[j])); p.perdue = 0; p.vue = self.image
                p.detectee = bb[j]
                p.vecteur = None if ab is None else ab[j]
            for p in perdues:
                p.perdue += 1
            # 3) nouvelles pistes pour les détections sûres non associées
            for j in libres:
                nouvelle = Piste(self.kf, bh[j], self.suivant, ch[j], None if ah is None else ah[j])
                nouvelle.vue = self.image
                self.pistes.append(nouvelle); self.suivant += 1
        self.pistes = [p for p in self.pistes if self.image - p.vue <= self.max_perdue]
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


def lire_gt(chemin):
    return np.loadtxt(chemin, delimiter=",")


def main():
    racine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", required=True, help="numéro du match (calibration, annotations, clip)")
    parser.add_argument("--source", choices=["fichier", "yolo", "gt"], default="fichier")
    parser.add_argument("--detections", type=Path, help="fichier de détections (avec --source fichier)")
    parser.add_argument("--st", type=Path, default=racine.parent / "data" / "SoccerTrackV2" / "mot",
                        help="dossier mot/ de SoccerTrack v2 (annotations <match>.txt et clips/<match>.mp4)")
    parser.add_argument("--calibrations", type=Path, default=racine / "calibrations")
    parser.add_argument("--images", type=int, default=0, help="nombre d'images traitées depuis le début (0 = toutes)")
    parser.add_argument("--k", type=int, default=1, help="on ne détecte qu'une image sur k")
    parser.add_argument("--conf", type=float, default=0.1, help="seuil de score des détections lues ou calculées")
    parser.add_argument("--bruit", type=float, default=0.0, help="gt : bruit gaussien sur les boîtes (px)")
    parser.add_argument("--perte", type=float, default=0.0, help="gt : probabilité de rater un joueur")
    parser.add_argument("--equipes", type=Path, help="gt : CSV numero;equipe;gardien")
    parser.add_argument("--memoire", type=float, default=5.0,
                        help="secondes pendant lesquelles un joueur sans boîte est gardé avant d'être oublié")
    parser.add_argument("--expansion", type=float, default=None,
                        help="IoU étendu : agrandissement des boîtes (défaut, choisi sur la validation : 0,3 sans "
                             "apparence (14 déc.), 1,0 avec --apparences (15 déc.))")
    parser.add_argument("--seuil-haut", type=float, default=0.5, help="score au-dessus duquel une détection est sûre")
    parser.add_argument("--seuil-bas", type=float, default=0.1, help="score minimal d'une détection peu sûre")
    parser.add_argument("--iou-min", type=float, default=0.2, help="IoU (étendu) minimal, 1re association")
    parser.add_argument("--iou-min2", type=float, default=0.5, help="IoU (étendu) minimal, 2e association")
    parser.add_argument("--sortie-boite", choices=["kalman", "detectee"], default="detectee",
                        help="boîte écrite pour une piste associée à l'image courante : celle du filtre de "
                             "Kalman, ou la boîte détectée (une piste non revue garde toujours celle du Kalman) ; "
                             "« detectee » choisi le 14 déc. sur la validation")
    parser.add_argument("--apparences", type=Path,
                        help="dossier de src/generer_apparences.py (<match>.npy), avec --source fichier")
    parser.add_argument("--poids-apparence", type=float, default=1.0,
                        help="poids w de l'apparence dans le score d'association (utilisé avec --apparences ; "
                             "1,0 choisi le 15 déc. sur la validation avec OSNet réentraîné : la position ne sert "
                             "plus que de porte, l'apparence choisit parmi les joueurs proches)")
    parser.add_argument("--ema", type=float, default=0.95,
                        help="mémoire de l'apparence moyenne d'une piste (moyenne glissante exponentielle)")
    parser.add_argument("--chevauchement", type=float, default=0.3,
                        help="IoU au-delà duquel une détection est « chevauchée » par une autre (0 = désactivé ; "
                             "utilisé avec --apparences ; 0,3 choisi le 15 déc. sur la validation) : la position y "
                             "reprend du poids et elle ne met pas à jour l'apparence de la piste")
    parser.add_argument("--poids-chevauche", type=float, default=0.5,
                        help="poids de l'apparence pour une détection chevauchée (avec --chevauchement)")
    parser.add_argument("--duree-min", type=float, default=0.0,
                        help="après coup : retire les pistes présentes moins de ce nombre de secondes (0 = aucune)")
    parser.add_argument("--lissage", type=float, default=1.0,
                        help="lissage des positions en mètres (Savitzky-Golay, fenêtre en secondes ; 0 = aucun)")
    parser.add_argument("--modele", type=Path, default=racine / "models" / "yolov8n_soccertrack.onnx")
    parser.add_argument("--video-sortie", action="store_true", help="écrit la vidéo annotée")
    parser.add_argument("--largeur", type=int, default=2048, help="largeur de la vidéo de sortie")
    parser.add_argument("--outdir", type=Path, default=racine / "results" / "suivi")
    args = parser.parse_args()
    if args.expansion is None:
        args.expansion = 1.0 if args.apparences else 0.3

    calib = charger_calibration(args.calibrations, args.match)
    rng = np.random.default_rng(0)
    vide = (np.zeros((0, 4)), np.zeros(0))
    equipes = {}
    if args.source == "gt":
        gt = lire_gt(args.st / f"{args.match}.txt")
        equipes = lire_equipes(args.equipes) if args.equipes else {}
        total = int(gt[:, 0].max()) + 1
    elif args.source == "fichier":
        if args.detections is None:
            raise SystemExit("--detections est obligatoire avec --source fichier")
        if args.apparences:  # lignes du fichier de détections et vecteurs d'apparence dans le même ordre
            brut = np.loadtxt(args.detections, delimiter=",", ndmin=2)
            vect = np.load(args.apparences / f"{args.match}.npy").astype(np.float32)
            if len(vect) != len(brut):
                raise SystemExit(f"{args.apparences / (args.match + '.npy')} ne correspond pas à {args.detections}")
            garde = brut[:, 6] >= args.conf
            brut, vect = brut[garde], vect[garde]
            bx = np.column_stack([brut[:, 2], brut[:, 3], brut[:, 2] + brut[:, 4], brut[:, 3] + brut[:, 5]])
            dets, apps = {}, {}
            for n in np.unique(brut[:, 0]).astype(int):
                i = brut[:, 0] == n
                dets[n], apps[n] = (bx[i], brut[i, 6]), vect[i]
        else:
            from detection import lire_detections
            dets, apps = lire_detections(args.detections, args.conf), {}
        annotations = args.st / f"{args.match}.txt"
        if annotations.exists():
            total = int(np.loadtxt(annotations, delimiter=",", usecols=0).max()) + 1
        else:  # match sans annotations : jusqu'à la dernière image du fichier de détections
            total = max(dets) + 1
    else:
        from detection import DetecteurTerrain
        detecteur = DetecteurTerrain(args.modele, calib)
        total = None
    lire_video = args.video_sortie or args.source == "yolo"
    capture = None
    fps = 25.0
    if lire_video:
        capture = cv2.VideoCapture(str(args.st / "clips" / f"{args.match}.mp4"))
        if not capture.isOpened():
            raise FileNotFoundError(args.st / "clips" / f"{args.match}.mp4")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if total is None else total
    if args.images:
        total = min(total, args.images)

    dossier = args.outdir / f"{args.source}_k{args.k}"
    dossier.mkdir(parents=True, exist_ok=True)
    sortie_mot = dossier / f"{args.match}.txt"
    sortie_pos = dossier / f"{args.match}_positions.csv"
    sortie_video = dossier / f"{args.match}.mp4"
    ecrivain = None
    suivi = ByteTrack(seuil_haut=args.seuil_haut, seuil_bas=args.seuil_bas, iou_min=args.iou_min,
                      iou_min2=args.iou_min2, expansion=args.expansion, max_perdue=int(round(args.memoire * fps)),
                      poids_apparence=args.poids_apparence if args.apparences else 0.0, ema=args.ema,
                      chevauchement=args.chevauchement if args.apparences else 0.0,
                      poids_chevauche=args.poids_chevauche)
    temps, lignes_mot, positions, vecteurs = [], [], [], []

    for n in range(total):
        image = None
        if capture is not None:
            ok, image = capture.read()
            if not ok:
                break
        boites = scores = classes = apparences = None
        if n % args.k == 0:
            if args.source == "gt":
                g = gt[gt[:, 0] == n]
                boites = np.stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]], axis=1)
                classes = np.array([equipes.get(int(i), -1) for i in g[:, 1]], dtype=int)
                garde = rng.random(len(boites)) >= args.perte
                boites, classes = boites[garde], classes[garde]
                boites = boites + rng.normal(0, args.bruit, boites.shape)
                scores = np.ones(len(boites))
            elif args.source == "fichier":
                boites, scores = dets.get(n, vide)  # image absente du fichier = aucune détection (pas None)
                if args.apparences:
                    apparences = apps.get(n, np.zeros((0, 512), dtype=np.float32))
            else:
                boites, scores = detecteur.detecter(image, args.conf)
        t0 = time.perf_counter()
        pistes = suivi.etape(boites, scores, classes, apparences)
        temps.append((time.perf_counter() - t0) * 1000)

        if pistes:
            b = np.array([p.detectee if (args.sortie_boite == "detectee" and p.vue == suivi.image) else p.boite()
                          for p in pistes])
            pos = projeter(calib, b)
            for p, (x1, y1, x2, y2), (xm, ym) in zip(pistes, b, pos):
                lignes_mot.append(f"{n},{p.id},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},-1,-1,-1,-1")
                positions.append((n, p.id, xm, ym))
                if args.apparences:  # apparence de la détection de cette image ; zéros si la piste est seulement prédite
                    vu = p.vue == suivi.image and p.vecteur is not None
                    vecteurs.append(p.vecteur if vu else np.zeros(512, dtype=np.float32))

        if args.video_sortie:
            bandeau = (f"{args.source} | image {n} | k={args.k} | {len(pistes)} joueurs suivis | "
                       f"{suivi.suivant - 1} identifiants crees")
            image = dessiner(image, pistes, bandeau)
            h = int(image.shape[0] * args.largeur / image.shape[1])
            image = cv2.resize(image, (args.largeur, h))
            if ecrivain is None:
                ecrivain = cv2.VideoWriter(str(sortie_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (args.largeur, h))
            ecrivain.write(image)
        if n % 500 == 0:
            print(f"image {n}/{total} : {len(pistes)} joueurs suivis, {suivi.suivant - 1} identifiants")
    if capture is not None:
        capture.release()
    if ecrivain:
        ecrivain.release()

    from detection import commit_git
    import json
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"images_traitees": n + 1, "identifiants": suivi.suivant - 1, "commit": commit_git(racine),
                   "format": "image,id,x,y,w,h,-1,-1,-1,-1 ; image à partir de 0"})
    (dossier / f"{args.match}_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    positions = np.array(positions, dtype=float).reshape(-1, 4)
    if args.duree_min > 0:  # après coup : pistes trop courtes retirées (fausses détections isolées)
        ids, nb = np.unique(positions[:, 1].astype(int), return_counts=True)
        gardees = set(ids[nb >= args.duree_min * fps].tolist())
        garde = np.isin(positions[:, 1].astype(int), list(gardees))
        lignes_mot = [l for l, g in zip(lignes_mot, garde) if g]
        positions = positions[garde]
        vecteurs = [v for v, g in zip(vecteurs, garde) if g] if vecteurs else vecteurs
        config["pistes_gardees"] = len(gardees)
        (dossier / f"{args.match}_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    sortie_mot.write_text("\n".join(lignes_mot) + "\n", encoding="utf-8")
    if args.apparences:  # ligne i = ligne i de <match>.txt et de <match>_positions_brutes.csv (pour src/recoller.py)
        np.save(dossier / f"{args.match}_apparences.npy", np.array(vecteurs, dtype=np.float16).reshape(-1, 512))
    def ecrire_positions(chemin, tableau):
        lignes = ["image,id,x_m,y_m"] + [f"{int(a)},{int(b)},{c:.2f},{d:.2f}" for a, b, c, d in tableau]
        chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    ecrire_positions(dossier / f"{args.match}_positions_brutes.csv", positions)
    if args.lissage > 0:  # choix du 26 nov. : Savitzky-Golay sur 1 s (validation)
        fenetre = int(round(args.lissage * fps)) | 1
        positions = lisser(positions, fenetre, "savgol")
    ecrire_positions(sortie_pos, positions)
    print(f"\nIdentifiants créés : {suivi.suivant - 1} (idéal : 22)")
    print(f"Coût du suivi seul : {np.median(temps):.2f} ms/image (médiane)")
    print(f"[OK] pistes : {sortie_mot}\n[OK] positions : {sortie_pos}" + (f"\n[OK] vidéo : {sortie_video}" if args.video_sortie else ""))


if __name__ == "__main__":
    main()
