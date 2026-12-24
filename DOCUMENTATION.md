# Documentation technique

**Ce n'est pas un outil médical.** Voir [§6](#6-ce-que-le-modèle-peut-prétendre).

## 1. Données

Radios thoraciques du Guangzhou Women and Children's Medical Center, publiées par
[Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010) : des enfants de 1 à 5 ans d'après
cet article (non relu ici, l'éditeur refuse l'accès automatique). Licence CC BY 4.0
([Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2)). La version Kaggle est
rangée en trois dossiers :

| Dossier | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| `train/` | 1 341 | 3 875 | 5 216 |
| `val/` | 8 | 8 | 16 |
| `test/` | 234 | 390 | 624 |

### Un même patient dans deux lots ?

Le patient se lit dans le nom du fichier (`person12_virus_34.jpeg`, `IM-0115-0001.jpeg`).
Vérifié le 24/12/2026 sur les fichiers :

- avec la clé (type d'infection, numéro), **aucun patient commun** entre `train/`, `val/` et `test/` ;
- si le numéro seul désignait un patient (bactérie et virus confondus), 170 numéros seraient
  communs à `train/` et `test/`, soit 320 des 390 pneumonies de test. Les noms de fichiers ne
  permettent pas de trancher, et la page Mendeley n'affirme l'indépendance des patients que pour
  les images de rétine (OCT) du même dépôt ;
- aucune image identique (empreinte MD5) n'est à cheval sur deux lots. 30 groupes d'images
  identiques existent à l'intérieur des lots.

`test/` est resté tel quel. Les résultats sont à lire avec cette réserve.

## 2. Découpage

`val/` n'a que 16 images : une erreur y vaut 6 points d'exactitude. Le script réunit
`train/` et `val/`, puis met de côté **15 % des patients** pour la validation
([lots.py](lots.py)). Sur le jeu actuel : 4 446 images d'apprentissage, 786 de validation,
aucun patient commun. Par prudence, bactérie et virus de même numéro restent du même côté.

## 3. Prétraitement

| Étape | Apprentissage | Validation, test, application |
|---|---|---|
| Redimensionnement 380 x 380 | oui | oui |
| Rotation jusqu'à 12°, contraste, luminosité, miroir horizontal | oui | non |
| Normalisation par la moyenne et l'écart-type de l'apprentissage | oui | oui |

La moyenne et l'écart-type sont écrits dans `modèles/<nom>.json`, à côté du modèle, et relus
par l'application. Sans ce fichier (modèles du 19/01/2026), elle prend 0,4823 et 0,2367.

**Pourquoi c'est important.** L'application utilisait les valeurs ImageNet, différentes pour
chaque canal : une radio grise devenait légèrement teintée. Sur le modèle du 19/01/2026 et les
624 radios de test :

| Normalisation | Sains reconnus | Malades détectés | AUC |
|---|---|---|---|
| Celle de l'entraînement | 206 sur 234 | 361 sur 390 | 0,967 |
| ImageNet (ancienne application) | **0 sur 234** | 390 sur 390 | 0,439 |

L'ancienne application répondait « pneumonie » à toutes les radios saines.

La rotation reste faible parce qu'une radio est prise droite. Le miroir horizontal place le
cœur à droite : c'est discutable, et son effet n'a pas été mesuré.

## 4. Modèle et entraînement

EfficientNet-B4 pré-entraîné sur ImageNet ([artefacts_pneumonia.py](artefacts_pneumonia.py)),
dont la dernière couche est remplacée par trois couches (1792, 512, 256, 1) avec normalisation
et abandon de neurones. La sortie est un score brut ; la sigmoïde est appliquée ensuite.

| | Phase 1 | Phase 2 |
|---|---|---|
| Couches entraînées | tête seule | tout le réseau |
| Adam, taux d'apprentissage | 1e-4 | 1e-5 |
| Époques au plus | 20 | 10 |

Lot de 16 images, arrêt anticipé (5 époques sans progrès), taux divisé par 5 après 3 époques
de stagnation, graine 42 (résultats proches d'un lancement à l'autre, non garantis identiques).

### Entraînement du 24/12/2026

Une seule graine (42), RTX 4060 Ti, lots de 16, images réduites d'avance à 380 x 380 sans perte
(mêmes pixels que le redimensionnement du script) : 26 minutes. La phase 1 a fait ses 20 époques,
la phase 2 s'est arrêtée à la 6e ; le modèle gardé est celui de sa 1re époque (perte de validation
0,058).

Ce qui le distingue du modèle du 19/01, entraîné avec le notebook :

| | 19/01 | 24/12 |
|---|---|---|
| Validation | les 16 images de `val/` | 786 images, 15 % des patients |
| Images d'apprentissage | 5 216 | 4 446 |
| Déplacement et zoom aléatoires (`RandomAffine`) | oui | non |
| Époques au plus en phase 1 | 16 | 20 |
| PyTorch | 2.5 | 2.13 |

### `pos_weight`

La perte pondère les exemples positifs par `NORMAL / PNEUMONIA`, environ **0,35**. C'est la
formule [de la documentation PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
pour **équilibrer** les classes : les deux pèsent autant. Comme les pneumonies sont
majoritaires, ce poids inférieur à 1 **baisse la sensibilité** au profit de la précision.
Il ne « favorise pas le rappel », contrairement à ce que disait l'ancienne documentation.
[tests/test_pos_weight.py](tests/test_pos_weight.py) le montre sur des nombres fabriqués :
sensibilité 0,76 avec un poids de 1/3, 0,94 avec un poids de 1.

## 5. Seuil et métriques

Le seuil de décision est **0,5**, dans l'application comme dans l'évaluation. Il n'a pas été
choisi. Le choisir demande de fixer d'abord ce qu'on veut (par exemple « manquer au plus 2 % des
malades »), puis de le lire sur la validation, jamais sur le test.

Modèle du 24/12, **sur la validation** (583 radios de malades, 203 de sains) :

| Seuil | Malades manqués | Fausses alertes |
|---|---|---|
| 0,05 | 5 (0,9 %) | 36 (17,7 %) |
| 0,10 | 11 (1,9 %) | 21 (10,3 %) |
| 0,20 | 19 (3,3 %) | 9 (4,4 %) |
| 0,30 | 25 (4,3 %) | 8 (3,9 %) |
| 0,50 | 44 (7,5 %) | 3 (1,5 %) |
| 0,70 | 65 (11,1 %) | 2 (1,0 %) |
| 0,90 | 111 (19,0 %) | 0 |

**Attention : ces taux ne se retrouvent pas sur le test.** Au seuil 0,5, la validation donne 7,5 %
de malades manqués et 1,5 % de fausses alertes ; le test donne 4,1 % et 20,9 %. L'AUC passe de
0,993 à 0,964. La validation vient des mêmes dossiers que l'apprentissage, et `test/` en diffère.
Elle a aussi servi à l'arrêt anticipé. Le tableau montre le sens du compromis, pas les taux à
attendre.

Le rapport d'évaluation donne sensibilité, spécificité, leurs intervalles à 95 %, précision, F1,
AUC, le nombre de malades manqués et le score d'une réponse constante. La comparaison des deux
modèles est dans le [README](README.md#résultats-mesurés). Image par image, le nouveau corrige 14
malades manqués par l'ancien et en manque 1 nouveau ; chez les sains, il corrige 1 fausse alerte
et en ajoute 22.

La précision (part de vrais malades parmi les alertes) dépend de la proportion de malades : ici
62,5 % du test. Dans une population où la maladie est rare, elle serait bien plus basse, à
sensibilité et spécificité égales.

---

## 6. Ce que le modèle peut prétendre

Il peut prétendre ceci : **sur ce jeu de test précis**, il distingue les deux dossiers avec les
résultats du README.

Il ne peut pas prétendre :

- marcher dans un autre hôpital : des réseaux de détection de pneumonie ont fait moins bien
  hors de leur hôpital dans 3 comparaisons sur 5, et reconnaissaient l'hôpital d'origine de
  l'image ([Zech et al., 2018](https://doi.org/10.1371/journal.pmed.1002683)) ;
- marcher chez l'adulte, avec un autre appareil ou sur une photo de cliché ;
- reconnaître autre chose que ses deux classes, ni montrer où il regarde ;
- donner une probabilité d'être malade : le score n'est pas calibré ;
- aider à soigner. Dans l'Union européenne, un logiciel destiné au diagnostic est un
  dispositif médical soumis au [règlement 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj).
  Ce projet n'en remplit aucune exigence.

## 7. Pistes non faites

| Piste | Ce qu'elle apporterait |
|---|---|
| Entraîner d'autres graines | Savoir quelle part des écarts vient du hasard |
| Une validation plus proche du test (autre tirage, validation croisée) | Un seuil qui tienne hors de l'apprentissage |
| Régler le seuil sur la validation | Un compromis choisi au lieu de subi |
| Cartes de chaleur (Grad-CAM) | Voir si le réseau regarde les poumons ou un marqueur du cliché |
| Calibration | Un score lisible comme une probabilité |
| Test sur un jeu d'un autre hôpital | La seule mesure de généralisation |
