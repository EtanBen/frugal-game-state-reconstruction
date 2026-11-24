# Analyse des erreurs du modèle affiné (validation, 24 nov. 2026)

Commande : `python scripts/analyser_erreurs.py` (toutes les images, seuil 0,25, fichiers `results/detections/yolov8n_soccertrack`).
Planches (une image par seconde) : `python scripts/analyser_erreurs.py --pas 25 --planche`.

## Avant et après la fusion des jonctions de tuiles (IoS 0,7)

| Détections en trop par image | 117093 avant | 117093 après | 132877 avant | 132877 après |
|---|---|---|---|---|
| Total | 1,86 | **1,31** | 2,01 | **1,48** |
| Isolées (aucun joueur annoté autour) | 1,13 | 1,12 | 1,21 | 1,19 |
| Doublons (2e boîte sur un joueur déjà retrouvé) | 0,67 | **0,14** | 0,78 | **0,27** |
| Mal placées | 0,05 | 0,05 | 0,01 | 0,01 |
| Part des doublons aux jonctions de tuiles | 88 % | 41 % | 72 % | 19 % |
| Rappel / précision | 97,3 / 92,0 % | 97,3 / 94,2 % | 99,4 / 91,6 % | 99,4 / 93,7 % |

Joueurs ratés par image (inchangés) : 0,59 sur 117093, 0,14 sur 132877, dont 74 à 88 % avec une détection proche mais mal placée.

## Ce que montrent les planches (après correction)

- **Isolées** (80 à 86 % de ce qui reste) : l'arbitre central dans presque tous les exemples (tenue noire en 117093, maillot rayé en 132877), plus quelques personnes près des bancs.
- **Doublons restants** : surtout l'arbitre debout juste à côté d'un joueur (il touche la boîte du joueur, d'où la catégorie), et quelques joueurs superposés. Les moitiés de joueurs aux jonctions ont presque disparu.
- **Joueurs ratés** : joueurs serrés (une boîte pour deux), et quelques cas où la boîte annotée elle-même semble décalée.

Conclusion : ce qui reste est surtout l'arbitre, une personne réelle sur le terrain mais non annotée. Piste pour plus tard : l'écarter par la couleur de sa tenue.
