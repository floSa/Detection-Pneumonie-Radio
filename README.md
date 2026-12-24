# Détection de pneumonie sur radios (exercice)

**En pause depuis le 24/12/2026.** Voir [Pour reprendre](#pour-reprendre).

**Un réseau EfficientNet-B4 (PyTorch) range une radio thoracique en `NORMAL` ou `PNEUMONIA`, avec une petite interface Streamlit pour l'essayer.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)

> **Ce n'est pas un outil médical.** C'est un exercice d'apprentissage, entraîné sur des radios
> d'enfants d'un seul hôpital, jamais validé sur d'autres patients ni d'autres appareils.
> Il ne doit servir à aucune décision de santé.

## Pour reprendre

**Fait** : normalisation de l'application corrigée, validation de 15 % des patients, et un
modèle réentraîné avec ce découpage, **avec une seule graine (42)**. Il est dans
`modèles/2026_12_24_pneumonia_model_b4_patients.pth` (et `.json`), à côté des anciens ;
l'application le propose en premier, les anciens restent dans la liste.

**Reste à faire**

- Entraîner d'autres graines : sans elles, on ne sait pas quelle part des écarts vient du hasard.
- Choisir le seuil de décision ([tableau](DOCUMENTATION.md#5-seuil-et-métriques)).
- La page « Modèle & Performances » n'a pas de rapport pour le nouveau modèle : il n'a pas été
  copié dans `pneumonia_results/`.

**Première commande** : `uv sync && uv run pytest`

**Puis, pour une autre graine** (carte NVIDIA, environ 6,5 Go libres à vérifier avec `nvidia-smi` ;
ajouter `batch_size=8` s'il en manque) :

```bash
uv run python -c "import train_pneumonia_pytorch as t; t.main(seed=1)"
```

Le modèle et le rapport sont nommés d'après la date : **renommer les fichiers de `modèles/` et le
dossier de `pneumonia_results/` avant de lancer la graine suivante le même jour**, sinon ils sont
écrasés. La graine 42 a pris 26 minutes sur une RTX 4060 Ti, avec des images réduites d'avance ;
à partir des originaux, ce sera plus long (non mesuré).

## Architecture

| Fichier | Rôle |
|---|---|
| [train_pneumonia_pytorch.py](train_pneumonia_pytorch.py) | Entraînement en deux phases, puis évaluation sur `test/` |
| [lots.py](lots.py) | Découpage apprentissage / validation par patient |
| [artefacts_pneumonia.py](artefacts_pneumonia.py) | Modèle, réglages de prétraitement, rapport et graphiques |
| [streamlit_app/](streamlit_app/) | Application : accueil, résultats d'un modèle, essai d'une image |

```mermaid
flowchart LR
  ds[(datas/chest_xray)] --> train[Entraînement]
  train --> mdl[(modèles/<br/>.pth et .json)]
  train --> res[(pneumonia_results/)]
  mdl --> app[Application]
  res --> app
```

## Documentation

| Document | Contenu |
|---|---|
| [DOCUMENTATION.md](DOCUMENTATION.md) | Données, entraînement, résultats mesurés, limites |
| [CHOIX_ARCHITECTURE.md](CHOIX_ARCHITECTURE.md) | Besoin, solutions possibles, choix retenu, ce qui le ferait changer |

## Démarrage

Prérequis : [uv](https://docs.astral.sh/uv/) ; une carte NVIDIA pour entraîner (l'inférence marche sur CPU).

1. Installer : `uv sync` (PyTorch et ses bibliothèques CUDA pèsent plusieurs Go).
2. Télécharger le jeu [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
   (compte Kaggle) et le placer ainsi : `datas/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/`.
3. Entraîner : `uv run python train_pneumonia_pytorch.py` (télécharge une fois les poids ImageNet).
4. Essayer : `uv run streamlit run streamlit_app/Home.py`, puis http://localhost:8510.

`datas/`, `modèles/` et `pneumonia_results/` ne sont pas versionnés.

## Résultats mesurés

Mêmes 624 radios de `test/`, seuil 0,5, mesurés le 24/12/2026. Intervalles à 95 % entre
parenthèses.

| Mesure | Modèle du 19/01 (notebook) | Modèle du 24/12 (découpage par patient) |
|---|---|---|
| Malades détectés (sensibilité) | 92,6 % (89,5 à 94,8) | **95,9 %** (93,4 à 97,5) |
| Malades manqués, sur 390 | 29 | **16** |
| Sains reconnus (spécificité) | **88,0 %** (83,2 à 91,6) | 79,1 % (73,4 à 83,8) |
| Fausses alertes, sur 234 | **28** | 49 |
| Exactitude | 90,9 % | 89,6 % |
| AUC | 0,967 | 0,964 |

**Le nouveau modèle n'est pas meilleur : il est réglé autrement.** Au même seuil, il manque moins
de malades et donne plus de fausses alertes ; l'AUC, qui ne dépend pas du seuil, reste à peu près
la même. Répondre toujours `PNEUMONIA` donne 62,5 % d'exactitude.

Une seule graine, et d'autres choses ont changé en même temps que le découpage (voir
[DOCUMENTATION.md](DOCUMENTATION.md#4-modèle-et-entraînement)) : l'écart ne peut pas être
attribué à une cause. Les intervalles supposent des images indépendantes ; il y en a plusieurs
par patient, la vraie incertitude est donc plus large.

## Tests

```bash
uv run pytest
```

Ils tournent sur de petites données fabriquées, sans télécharger ni le jeu ni les poids.

## Limites connues

- Une seule graine entraînée avec le nouveau découpage.
- La validation ne ressemble pas au test : un seuil choisi sur elle ne donnera pas les mêmes taux
  sur le test.
- Le seuil de 0,5 n'a pas été réglé et le score n'est pas calibré.
- L'application répond à n'importe quelle image, même si ce n'est pas une radio.
- Le [notebook](pneumonia_detection_colab.ipynb) est conservé comme trace de l'entraînement du
  19/01/2026. Il garde l'ancien découpage et n'est pas maintenu.

## Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| PyTorch 2.13, torchvision 0.28 | Réseau et transformations | BSD-3-Clause |
| scikit-learn, NumPy | Métriques, calcul | BSD-3-Clause |
| matplotlib, seaborn | Graphiques | licence matplotlib, BSD-3-Clause |
| Pillow | Lecture des images | MIT-CMU |
| Streamlit | Interface | Apache-2.0 |
| [Jeu de radios](https://data.mendeley.com/datasets/rscbjbr9sj/2) (Kermany et al.) | Données | CC BY 4.0 |
| **Ce projet** | Code | aucun fichier `LICENSE` : aucune licence déclarée |
