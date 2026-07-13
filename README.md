# Détection de Pneumonie par Deep Learning

**Application d'aide au diagnostic médical : un modèle EfficientNet-B4 (PyTorch) classe une radiographie thoracique en `NORMAL` vs `PNEUMONIA`, avec une interface Streamlit pour visualiser les performances et tester une image.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-0.19.0-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)

Le modèle repose sur une architecture **EfficientNet-B4** entraînée en *transfer learning*, optimisée pour minimiser les Faux Négatifs (maximisation du Rappel via `pos_weight`).

---

## Documentation

| Document | Contenu |
|---|---|
| [DOCUMENTATION.md](DOCUMENTATION.md) | Doc technique complète : problème médical, données, architecture, protocole, métriques, **limites cliniques** |
| [pneumonia_detection_report.md](pneumonia_detection_report.md) | Rapport narratif (justifications médicales détaillées) |
| [dataset_info.md](dataset_info.md) | Obtention et préparation du dataset Chest X-Ray |

---

## Aperçu de l'application

##### Page 1 — Tableau de bord du modèle entraîné
![Modèle et Performances](datas/pneumonie_app_01.png)
*Courbes d'apprentissage, matrice de confusion et rapport d'évaluation.*

##### Page 2 — Test et diagnostic
![Test Images](datas/pneumonie_app_02.png)
*Chargement d'une radiographie et diagnostic instantané.*

> Les captures vivent dans `datas/` (dossier non versionné) : elles ne s'affichent qu'en local.

---

## Architecture

Projet modulaire : un moteur d'entraînement PyTorch en ligne de commande, une librairie d'artefacts (modèle + visualisations), et une application Streamlit multi-pages pour l'exploration et l'inférence.

```mermaid
flowchart LR
  subgraph Donnees
    ds[(datas/chest_xray<br/>train/val/test)]
  end
  subgraph Entrainement
    train[train_pneumonia_pytorch.py] -->|EfficientNet-B4 + tete custom| art[artefacts_pneumonia.py]
    ds --> train
    art -->|.pth| mdl[(modeles/)]
    art -->|plots + rapport| res[(pneumonia_results/)]
  end
  subgraph Application
    app[streamlit_app/Home.py] --> mdl
    app --> res
  end
```

```text
image_detection_pneumonia/
├── streamlit_app/                 # Application web
│   ├── Home.py                    # Point d'entrée (accueil)
│   └── pages/                     # Pages de l'application
│       ├── 1_📊_Modèle_et_Performances.py
│       └── 2_🩺_Test_Images.py
├── train_pneumonia_pytorch.py     # Moteur d'entraînement (script principal)
├── artefacts_pneumonia.py         # Création du modèle, visualisations, sauvegardes
├── main.py                        # Point d'entrée minimal du package
├── pneumonia_detection_colab.ipynb# Variante d'entraînement Colab
├── datas/                         # Données (non versionné)
│   └── chest_xray/                # train / val / test
├── modèles/                       # Poids des modèles (.pth) — non versionné
└── pneumonia_results/             # Rapports & graphiques par date — non versionné
```

> Détails et décisions techniques : [DOCUMENTATION.md](DOCUMENTATION.md).

---

## Démarrage

**Prérequis**
- Python **3.12** (voir [`.python-version`](.python-version)) — sur Ubuntu/WSL : `sudo apt install python3-venv`
- WSL2 ou Linux natif
- Carte graphique NVIDIA (CUDA) recommandée pour l'entraînement ; les wheels PyTorch visent CUDA 12.1 (voir [`requirements.txt`](requirements.txt))
- Le dataset Chest X-Ray placé dans `datas/chest_xray/` (voir [dataset_info.md](dataset_info.md))

**Installation avec uv** (recommandé — le dépôt fournit `pyproject.toml` et `uv.lock`)

```bash
uv sync
```

**Alternative avec pip / venv**

```bash
python3 -m venv image_detection_pneumonia_env
source image_detection_pneumonia_env/bin/activate
pip install -r requirements.txt
```

---

## Utilisation

**Lancer l'application web (Streamlit)** — méthode recommandée pour visualiser les performances et tester le modèle :

```bash
streamlit run streamlit_app/Home.py
```

**Lancer un entraînement (ligne de commande)** :

```bash
python train_pneumonia_pytorch.py
```

Le script génère un modèle dans `modèles/` et les graphiques + rapport dans `pneumonia_results/<date>/`.

---

## Performance et métriques

Entraînement en **deux phases** :
1. **Phase 1 (backbone gelé)** : adaptation de la tête de classification seule.
2. **Phase 2 (fine-tuning)** : ajustement fin de tout le réseau à faible taux d'apprentissage.

**Objectif prioritaire : le Rappel (Recall).** En médecine, rater un malade (Faux Négatif) est plus grave qu'alerter un patient sain (Faux Positif). Le poids de classe `pos_weight` est ajusté pour favoriser la sensibilité.

> **À noter** : le biais vers le rappel provient de `pos_weight` ; le **seuil de décision reste fixé à 0,5** dans le code. Un réglage explicite du seuil n'est pas implémenté (voir [DOCUMENTATION.md §8](DOCUMENTATION.md)).

### Hyperparamètres clés

Valeurs lues dans [`train_pneumonia_pytorch.py`](train_pneumonia_pytorch.py) et [`artefacts_pneumonia.py`](artefacts_pneumonia.py).

| Paramètre | Valeur |
|---|---|
| Résolution d'entrée | **380×380** |
| Batch size | **16** |
| Époques | **20** (Phase 1) + **10** (Phase 2) |
| Optimiseur | Adam, LR **1e-4** puis **1e-5** |
| Perte | `BCEWithLogitsLoss(pos_weight)` |
| Régularisation | Early Stopping (patience 5) + `ReduceLROnPlateau` (factor 0.2, patience 3) |
| Mixed Precision | AMP (`autocast` + `GradScaler`) |
| Seed | 42 |

> Protocole et choix détaillés : [DOCUMENTATION.md](DOCUMENTATION.md).

---

## Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| PyTorch / torchvision | Deep learning + EfficientNet-B4 | BSD-3-Clause |
| scikit-learn | Métriques (recall, ROC/AUC) | BSD-3-Clause |
| matplotlib / seaborn | Graphiques | matplotlib / BSD-3-Clause |
| Streamlit | Interface web | Apache-2.0 |
| Pillow / NumPy / tqdm | Images / calcul / progression | HPND / BSD / MPL-2.0 |
| Dataset Chest X-Ray (Pneumonia) | Données | CC BY 4.0 (Mendeley) — *à confirmer* |
| **Ce projet** | Code | MIT — Copyright (c) 2026 floSa |
