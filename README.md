# Reconstruction frugale de l'état de jeu en football

**Détection par tuiles, quantification et distillation sur CPU**

Projet d'études et de recherche (PER) 2026-2027 — Polytech Nice Sophia, MAM5, mineure Science des Données
Thématique : *Efficient Machine Learning (Frugal Machine Learning)*

Camille Veillon & Etan Benchiha — encadrant : Lionel Fillatre

>  Projet en cours. Ce dépôt est en construction.

---

## Contexte

Les clubs professionnels disposent des positions de leurs joueurs (tracking optique, GPS) pour analyser l'organisation collective : bloc équipe, distances entre les lignes, replacements. Les clubs amateurs n'y ont pas accès.

Pourtant, de plus en plus de clubs amateurs filment leurs matchs avec une caméra fixe placée en haut de la tribune. Les solutions commerciales existantes traitent ces vidéos dans le cloud, sur abonnement. Or un club amateur dispose en général d'un simple ordinateur portable, **sans carte graphique**.

## Objectif

Construire un outil qui, à partir de la vidéo d'un match filmé en plan fixe, produit **sur un PC sans GPU** :

- la position de chaque joueur sur le terrain, en mètres, image par image ;
- leurs trajectoires, avec un identifiant par joueur ;
- une mini-carte (vue de dessus du terrain) ;
- une vidéo annotée.

Cas d'usage visé : le club filme son match du dimanche, lance le traitement le soir sur le PC du club, et dispose le lendemain des positions et de la mini-carte pour préparer la séance vidéo.

## Problématique : 

> Jusqu'où peut-on réduire le coût de calcul sans dégrader la qualité des positions, et quels leviers forment le front de Pareto sur un CPU grand public ?

Détecter 22 joueurs sur une image panoramique de 4096×1080 pixels coûte cher : les joueurs éloignés ne mesurent que quelques dizaines de pixels. Tout ce qui réduit le calcul (image plus petite, modèle plus petit, moins d'images traitées) risque de faire perdre des joueurs. Il n'existe donc pas de réglage à la fois le moins cher et le meilleur : on cherche les **meilleurs compromis** entre :

- le **coût** : secondes de calcul pour traiter une minute de vidéo ;
- la **qualité** : qualité du suivi (HOTA) et erreur de position en mètres.

## Approche

```
Vidéo plan fixe ─► Découpage en tuiles ─► Détection (YOLOv8) ─► Suivi (ByteTrack) ─► Projection sur le terrain ─► CSV, mini-carte, vidéo
                                                                              
```

1. **Détection par tuiles** : la bande de l'image contenant le terrain est découpée en tuiles qui se chevauchent, pour ne pas perdre les petits joueurs.
2. **Suivi** : ByteTrack (filtre de Kalman + algorithme hongrois), léger et sans réseau d'apparence.
3. **Projection** : correction de la distorsion puis homographie, appliquées uniquement aux points des pieds des joueurs. La caméra étant fixe, la calibration est faite une seule fois.

Le coût de calcul s'écrit simplement :

$$C = 60 \cdot \frac{f}{k} \cdot n_t \cdot t$$

avec `f` la fréquence de la vidéo, `k` le pas temporel (une image traitée sur `k`), `n_t` le nombre de tuiles et `t` le temps d'inférence d'une tuile. Chaque levier frugal agit sur l'un de ces facteurs :

| Levier | Facteur |
|---|---|
| Quantification int8 | `t` |
| Distillation (grand modèle → petit modèle) | `t` |
| Résolution | `t` |
| Nombre et taille des tuiles | `n_t` |
| Pas temporel | `k` |

Premières mesures, sans aucune optimisation : environ **21 minutes de calcul pour une minute de vidéo**.

- **Objectif minimal** : traiter un match de 90 minutes en une nuit, ce qui demande un gain d'un facteur 4.
- **Objectif ambitieux** : le temps réel, ce qui demande un gain d'un facteur 21.

## Données

- **[SoccerTrack v2](https://arxiv.org/abs/2508.01802)** (jeu principal) : 10 matchs universitaires filmés en plan fixe panoramique 4096×1080. On utilise les extraits annotés (boîtes et identifiants des 22 joueurs), la calibration et les positions sur le terrain. Le découpage se fait par match : 6 pour l'entraînement, 2 pour la validation, 2 pour le test.
- **[SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate)** (secondaire) : séquences TV dont les lignes du terrain sont annotées. Elles serviront pour une calibration automatique, en bonus.

## Livrable

Un démonstrateur livré sous forme d'image Docker, qui fonctionne sur CPU, en trois étapes :

1. **Calibration** : on clique quelques points du terrain, une fois par installation de caméra.
2. **Traitement** : on choisit un profil (précis, équilibré ou rapide), chacun issu du front de Pareto.
3. **Résultats** : un CSV des positions, une vidéo annotée, une mini-carte et un rapport de coût (temps, RAM).

## Outils

Python, NumPy, OpenCV, PyTorch et Ultralytics (entraînement sur les GPU Kaggle), ONNX Runtime (inférence et quantification sur CPU), TrackEval (HOTA), Docker.

---

## Utilisation du dépôt

### Organisation attendue

Les données lourdes ne sont pas versionnées. Les scripts les cherchent dans un dossier `data/` placé **à côté** du dépôt :

    PER/
    ├─ data/
    │   └─ SoccerTrackV2/                    téléchargé avec scripts/soccertrack_v2.py
    │       ├─ mot/                           10 extraits de 4 min + boîtes des 22 joueurs
    │       └─ raw/                           calibration (65 points annotés par match)
    └─ frugal-game-state-reconstruction/     ce dépôt

### Contenu

| Fichier | Rôle |
|---|---|
| `src/bench.py` | latence, images/s, secondes de calcul par minute de vidéo, pic de RAM |
| `src/detect.py` | détection de personnes sur une image (YOLO ONNX), image annotée |
| `src/export_yolo.py` | export d'un YOLO pré-entraîné en ONNX fp32 |
| `src/test_panorama.py` | panorama SoccerTrack v2 : image entière 640 ou 1280 contre tuiles |
| `scripts/soccertrack_v2.py` | liste et téléchargement partiel de SoccerTrack v2 (Hugging Face) |
| `scripts/visualiser_calibration.py` | dessine les points annotés sur une image et mesure la courbure des lignes |
| `scripts/calibration_reference.py` | reproduit la calibration officielle (fisheye OpenCV) et mesure son erreur en mètres |
| `scripts/calibration_coefs.py` | modèle fisheye avec 2, 3 ou 4 coefficients |
| `scripts/calibration_brown.py` | notre calibration : modèle de Brown, rectitude des lignes, homographie, affinage conjoint |
| `scripts/sauver_calibration.py` | écrit la calibration retenue de chaque match dans `calibrations/<match>.json` |
| `src/calibration.py` | module du pipeline : pixel vers mètres, masque du terrain, placement des tuiles |
| `src/detection.py` | **la** détection du pipeline (tuiles placées par la calibration, réseau ONNX, fusion, filtre hors terrain) et lecture des fichiers de détections |
| `src/reference_detection.py` | mesure d'un détecteur par match et par jeu : rappel, précision, AP50 (seuil bas), coût, configuration complète |
| `src/generer_detections.py` | fichiers de détections pour le suivi, toutes les images, format MOT |
| `src/projection.py` | projection en mètres (pieds -> calibration) de pistes, détections ou annotations MOT ; écart en mètres avec les annotations |
| `src/lissage.py` | lissage temporel des positions (Savitzky-Golay, 1 s, appliqué par `track.py`) et choix du réglage (`--evaluer`) |
| `src/mini_carte.py` | mini-carte vue de dessus à partir des positions en mètres du suivi (vidéo, ou image PNG pour les diapositives), avec la vidéo d'origine au-dessus en option |
| `src/evaluer_suivi.py` | HOTA, DetA, AssA, MOTA, IDF1 du suivi avec TrackEval (`pip install git+https://github.com/JonathonLuiten/TrackEval.git`) ; résultats dans `results/evaluation_suivi.csv` |
| `src/evaluer_terrain.py` | GS-HOTA sans attributs (positions en mètres + identités, tolérance gaussienne de 5 m), vérité terrain = pieds annotés projetés avec notre calibration ; résultats dans `results/evaluation_terrain.csv` |
| `src/regler_suivi.py` | réglage du suivi sur la validation (un paramètre à la fois, puis combinaison ; `--essai` pour un seul réglage) ; résultats dans `results/reglage_suivi.csv` |
| `scripts/analyser_erreurs.py` | catégories des erreurs du détecteur (arbitre, doublons aux jonctions, joueurs serrés) et planches d'exemples |
| `scripts/preparer_dataset_yolo.py` | tuiles 640 et étiquettes YOLO des matchs d'entraînement et de validation, pour l'affinage |
| `notebooks/affinage_yolov8n_kaggle.ipynb` | affinage de YOLOv8n sur GPU Kaggle et export ONNX |
| `src/pipeline.py` | **pipeline de référence complète en une commande** : détection, apparence, suivi, recollage, équipes ; positions finales par équipe |
| `src/recoller.py` | recollage des pistes après coup (temps, distance atteignable sur le terrain, apparence) |
| `src/equipes.py` | équipes (couleur des maillots), gardiens, arbitre et personnes au bord du terrain (retirés) |
| `src/generer_apparences.py` | apparence de chaque détection (OSNet, via boxmot), calculée une fois et stockée dans `results/apparences/<réseau>/` (non versionné) |
| `scripts/preparer_kaggle_reid.py` | zip pour Kaggle (annotations et extraits des matchs d'entraînement et de validation, détections, poids OSNet, code) |
| `notebooks/reid_osnet_kaggle.ipynb` | réentraînement d'OSNet sur nos 6 matchs d'entraînement (GPU Kaggle) et apparences de la validation |
| `src/track.py`, `src/kalman.py` | suivi ByteTrack simplifié (filtre de Kalman, association hongroise) : lit un fichier de détections, détecte en direct ou part des annotations ; écrit les pistes (MOT), les positions en mètres et, en option, la vidéo annotée |
| `calibrations/` | calibration de chaque match (JSON) |
| `results/` | CSV de mesures et images (détection, calibration) |
| `models/`, `data/` | non versionnés ; le modèle COCO se régénère avec `src/export_yolo.py`, le modèle affiné avec le notebook |

### Installation (hors Docker)

    pip install -r requirements.txt

OpenCV doit être en version **4.10** : `cv2.fisheye.calibrate` plante avec OpenCV 5.0. Sur un PC avec écran, installer plutôt `opencv-python==4.10.0.84` (la version headless n'ouvre pas de fenêtre).

### Données

Depuis le dossier `PER` (il faut un compte Hugging Face et accepter les conditions du jeu de données, voir l'en-tête du script) :

    python frugal-game-state-reconstruction/scripts/soccertrack_v2.py --lister
    python frugal-game-state-reconstruction/scripts/soccertrack_v2.py --telecharger "raw/*" "mot/*"

Environ 6,2 Go. Les vidéos complètes des matchs (`videos/`) ne sont pas nécessaires.

### Calibration et distorsion

    python frugal-game-state-reconstruction/scripts/visualiser_calibration.py --match 117093
    python frugal-game-state-reconstruction/scripts/calibration_reference.py --match tous
    python frugal-game-state-reconstruction/scripts/calibration_brown.py --match tous --modele k1k2k3p1 --homographie tous --affinage conjoint

Le dernier calcul prend plusieurs minutes : chaque match est recalibré 65 fois (un point laissé de côté à chaque fois).

Résultats du 18 nov. 2026 : erreur de position sur le terrain, en laissant chaque point annoté de côté, moyenne des 8 matchs en 4096 px.

| Méthode | Erreur moyenne |
|---|---|
| Calibration officielle (fisheye, 2 coefficients) | 2,64 m |
| Brown k1, k2 (rectitude des lignes puis homographie) | 1,70 m |
| Brown k1, k2, k3 | 1,44 m |
| Brown k1, k2, k3, p1 | 1,16 m |
| Brown k1, k2, k3, p1 + affinage conjoint | 0,75 m |

### Détection (Docker, console cmd, depuis le dossier du dépôt)

Construire l'image d'exécution (légère, sans PyTorch) :

    docker build -t per-frugal .

Exporter un modèle (une seule fois, image dédiée) :

    docker build --target export -t per-frugal-export .
    docker run --rm -v "%cd%\models:/app/models" per-frugal-export python src/export_yolo.py --weights yolov8n.pt --out models/yolov8n_fp32.onnx

Mesurer le coût sur un clip :

    docker run --rm -v "%cd%\models:/app/models" -v "%cd%\src:/app/src" -v "%cd%\data:/app/data" -v "%cd%\results:/app/results" per-frugal python src/bench.py --model models/yolov8n_fp32.onnx --video data/clip.mp4 --tag fp32_ref

Test panorama SoccerTrack v2 :

    docker run --rm -v "%cd%\models:/app/models" -v "%cd%\src:/app/src" -v "%cd%\results:/app/results" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/test_panorama.py --video st/clips/117093.mp4 --gt st/117093.txt

Monter `src` évite de reconstruire l'image après chaque modification du code.

Premiers résultats (29 oct. 2026, Ryzen 5 5500U, YOLOv8n fp32, extrait 117093, 30 images) :

| Mode | Rappel (22 joueurs) | ms / image | s de calcul / min de vidéo |
|---|---|---|---|
| Image entière 640 | 2,6 % | 124 | 185 |
| Image entière 1280 | 42,6 % | 486 | 728 |
| Tuiles 640 (7 tuiles) | 92,4 % | 845 | 1268 |

Règle de mesure : toujours le même clip, la même machine et le même nombre de threads ; les chiffres comparés entre eux viennent de la même exécution.

### Jeux de matchs

Découpage officiel de SoccerTrack v2 (page du jeu de données sur Hugging Face). On ajuste sur l'entraînement, on choisit sur la validation, le test reste verrouillé jusqu'à la fin.

| Jeu | Matchs |
|---|---|
| Entraînement | 117092, 118575, 118576, 118577, 118578, 128058 |
| Validation | 117093, 132877 |
| Test | 128057, 132831 |

### Référence de détection (19 nov. 2026)

    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py --controle

Commande sur une seule ligne. YOLOv8n fp32 COCO, une image par seconde de chaque extrait, Ryzen 5 5500U, 12 threads. Détail par match dans `results/detection/`.

| Jeu | Rappel (IoU 0,5) | Précision | AP50 |
|---|---|---|---|
| Entraînement | 87,3 % | 81,1 % | 0,775 |
| Validation | 94,1 % | 78,0 % | 0,834 |
| Test | 88,8 % | 74,6 % | 0,767 |

Coût : 549 ms par image en moyenne, soit 13,7 min de calcul par minute de vidéo.

### Résultats sur la validation (24 nov. 2026)

117093 + 132877, une image par seconde, `results/detection/mesures_detection.csv`.

| Détecteur | Rappel | Précision | AP50 | Détections par image |
|---|---|---|---|---|
| YOLOv8n COCO | 94,1 % | 78,0 % | 0,853 | 26,5 |
| YOLOv8n affiné sur SoccerTrack | 98,3 % | 91,9 % | 0,973 | 23,5 |
| Affiné + fusion des jonctions de tuiles | **98,3 %** | **93,9 %** | **0,974** | 23,0 |

Ce qui reste en trop est surtout l'arbitre (non annoté), voir `results/analyse_erreurs/resume.md`. Écart en mètres dû à la détection (pieds de nos boîtes contre pieds annotés) : 0,18 m en moyenne, 90 % sous 0,4 m ; la calibration (0,75 m) reste le facteur limitant.

Temps : environ 500 à 560 ms par image (7 tuiles, Ryzen 5 5500U, 12 threads) ; le réseau est le même pour les trois, la fusion ne coûte rien de mesurable. Règle de mesure des temps : secteur, mode Équilibré, navigateur réduit à un onglet, rien d'autre qui calcule, variantes comparées dans la même séance (le PC chaud ralentit d'environ 10 %). Committer le code avant une mesure qu'on garde : `mesurer.bat` et `generer.bat` notent le commit dans le CSV, suivi de `+modifs` si `src`, `scripts` ou `calibrations` ont des modifications non commitées.

### Mesurer un détecteur

Raccourci depuis la console cmd : `mesurer models\yolov8n_soccertrack.onnx` (fichier `mesurer.bat`, options du script ajoutées à la suite). Équivalent Docker :

    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/reference_detection.py --modele models/yolov8n_soccertrack.onnx

Par défaut : matchs de validation, une image par seconde, deux passes par image (seuil 0,25 chronométré pour le rappel, la précision et le temps ; seuil 0,001 non chronométré pour l'AP50). Résultats par match et par jeu ajoutés dans `results/detection/mesures_detection.csv`, avec la configuration et le commit.

### Détections pour le suivi

Raccourci : `generer models\yolov8n_soccertrack.onnx` (fichier `generer.bat`). Équivalent Docker :

    docker run --rm -v "%cd%:/app" -v "%cd%\..\data\SoccerTrackV2\mot:/app/st" per-frugal python src/generer_detections.py --modele models/yolov8n_soccertrack.onnx

Un fichier par match dans `results/detections/<modèle>/`, toutes les images, seuil 0,1 : `image,-1,x,y,w,h,score,-1,-1,-1` (image à partir de 0, pixels de l'image complète). Environ 55 min par match. Lecture : `from detection import lire_detections`.

### Suivi (pipeline complet)

    python src/track.py --match 117093 --source fichier --detections results/detections/yolov8n_soccertrack/117093.txt

Sorties dans `results/suivi/<source>_k<k>/` : `<match>.txt` (pistes MOT, image à partir de 0), `<match>_positions.csv` (mètres, origine au coin, lissées sur 1 s ; `_positions_brutes.csv` sans lissage), `<match>.mp4` avec `--video-sortie`. Options : `--k 5` (une image sur 5 détectée), `--source yolo` (détection en direct), `--source gt` (annotations, avec `--bruit` et `--perte`), `--images 500`. La mémoire d'un joueur perdu (`--memoire`, 5 s) est comptée en images, quel que soit k.

Mini-carte : `python src/mini_carte.py --match 117093 --positions results/suivi/fichier_k1/117093_positions.csv --images 750 --avec-video --annotations` (30 s de vidéo ; `--png 300` pour une seule image).

Évaluation (HOTA) : `python src/evaluer_suivi.py --pistes results/suivi/fichier_k1` (matchs de validation par défaut ; `--pistes results/suivi/gt_k1` sert de test et doit donner presque 100 %).

Évaluation sur le terrain (GS-HOTA sans attributs) : `python src/evaluer_terrain.py --pistes results/suivi/fichier_k1` (`--brutes` pour les positions sans lissage, `--verif` doit donner 100 %).

### Pipeline complète (15 déc. 2026)

    python src/pipeline.py --match 117093 --mini-carte --evaluer

Réutilise les détections (`results/detections/`) et les apparences (`results/apparences/`) si elles existent, sinon les calcule (Docker pour la détection, `..\venv-reid` pour l'apparence). Sorties dans `results/pipeline/<match>/`, dont `<match>_positions_finales.csv` : `image, id, x_m, y_m, role, equipe` (rôle joueur ou gardien, équipe A ou B). `--mini-carte` : vidéo de 30 s, image de la caméra et mini-carte aux couleurs des maillots. `--evaluer` : HOTA et GS-HOTA (match annoté).

| Validation (117093 + 132877) | HOTA | GS-HOTA | DetA | AssA | Identifiants (44 joueurs) |
|---|---|---|---|---|---|
| ByteTrack d'origine (25 nov.) | 53,6 % | 62,1 % | 77,7 % | 37,0 % | 251 |
| Pipeline complète (15 déc.) | **81,8 %** | **88,6 %** | 88,2 % | 75,9 % | 75 |

### Suivi amélioré (13-15 déc. 2026)

Mesures : HOTA sur les boîtes (comme le SoccerTrack Challenge 2025) et GS-HOTA sur le terrain (tolérance de 5 m, vérité terrain = pieds annotés projetés avec notre calibration). Réglages choisis sur la validation avec `src/regler_suivi.py`.

| Validation (117093 + 132877) | HOTA | GS-HOTA | AssA | Identifiants (44 joueurs) |
|---|---|---|---|---|
| ByteTrack d'origine (25 nov.) | 53,6 % | 62,1 % | 37,0 % | 251 |
| + boîte détectée en sortie, IoU étendu 0,3 | 59,1 % | 63,7 % | 41,8 % | 277 |
| + apparence, OSNet pré-entraîné (MSMT17) | 67,0 % | 72,3 % | 53,6 % | 262 |
| **+ apparence, OSNet réentraîné sur nos matchs** | **76,2 %** | **82,3 %** | **69,0 %** | 216 |

Avec l'apparence, la position ne sert plus que de porte (IoU étendu minimal) et l'apparence choisit parmi les joueurs proches (poids 1,0, mémoire de l'apparence 0,95, IoU étendu 1,0 : valeurs par défaut de `track.py` avec `--apparences`). Score de validation un peu flatteur (tout est choisi dessus) ; le test (128057, 132831) reste verrouillé.

Chaîne avec l'apparence :

1. Environnement séparé pour OSNet : `python -m venv ..\venv-reid` puis `..\venv-reid\Scripts\python -m pip install boxmot` (version 26.0.0).
2. Apparences : sur le PC, `..\venv-reid\Scripts\python src/generer_apparences.py --poids ..\modeles_reid\osnet_x1_0_soccertrack.pt` (environ 1 h 45 par match sur processeur), ou sur Kaggle avec `notebooks/reid_osnet_kaggle.ipynb` (environ 6 min par match sur GPU).
3. Suivi : `python src/track.py --match 117093 --source fichier --detections results/detections/yolov8n_soccertrack/117093.txt --apparences results/apparences/osnet_x1_0_soccertrack`

Poids réentraînés `osnet_x1_0_soccertrack.pt` (9 Mo) et apparences (environ 140 Mo par match) : non versionnés, disponibles dans les sorties du notebook Kaggle.

**Coût** : l'apparence (OSNet x1.0, environ 24 joueurs par image) coûte environ 1 s par image sur le processeur du PC, soit le double de la détection.

### Affinage de YOLOv8n (23 nov. 2026)

1. Préparer les tuiles (environ 10 min, sortie dans `PER/data/yolo_soccertrack`, environ 4,5 Go) :

        python scripts\preparer_dataset_yolo.py --controle

2. Envoyer le dossier zippé sur Kaggle comme jeu de données privé, puis lancer `notebooks/affinage_yolov8n_kaggle.ipynb` avec un GPU et Internet (« Save & Run All »).
3. Placer `yolov8n_soccertrack.onnx` dans `models/`. Courbes d'apprentissage et exemples dans `results/affinage/`.

Sur les tuiles de validation (métriques d'Ultralytics, non comparables à la référence) : précision 95,2 %, rappel 97,2 %, mAP50 0,981.
