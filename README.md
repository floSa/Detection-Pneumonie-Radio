# Détection de pneumonie sur radios (exercice)

**Un réseau EfficientNet-B4 (PyTorch) range une radio thoracique en `NORMAL` ou `PNEUMONIA`, avec une petite interface Streamlit pour l'essayer.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)

> **Ce n'est pas un outil médical.** C'est un exercice d'apprentissage, entraîné sur des radios
> d'enfants d'un seul hôpital, jamais validé sur d'autres patients ni d'autres appareils.
> Il ne doit servir à aucune décision de santé.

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

Modèle du 19/01/2026 (entraîné avec le notebook), 624 radios de `test/`, seuil 0,5,
recalculé le 24/12/2026 sur CPU :

| Mesure | Valeur | Intervalle à 95 % |
|---|---|---|
| Sensibilité (malades détectés) | **92,6 %**, soit 29 manqués sur 390 | 89,5 à 94,8 % |
| Spécificité (sains reconnus) | **88,0 %**, soit 28 fausses alertes sur 234 | 83,2 à 91,6 % |
| Exactitude | 90,9 % (répondre toujours `PNEUMONIA` donne déjà 62,5 %) | |
| AUC | 0,967 | |

Ces intervalles supposent des images indépendantes. Elles ne le sont pas (plusieurs radios
par patient) : la vraie incertitude est plus large.

## Tests

```bash
uv run pytest
```

Ils tournent sur de petites données fabriquées, sans télécharger ni le jeu ni les poids.

## Limites connues

- Le modèle actuel a été choisi sur 16 images de validation. Le script corrige ce découpage,
  mais **aucun modèle n'a encore été réentraîné** avec.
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
