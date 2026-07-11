# 🫁 Détection de Pneumonie par Deep Learning (IA)

![Badge PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Badge Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Badge Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

Ce projet est une application d'Intelligence Artificielle conçue pour **assister le diagnostic médical**. Elle analyse des radiographies thoraciques (Chest X-Ray) pour détecter la présence de foyers infectieux caractéristiques de la **Pneumonie**.

Le modèle repose sur une architecture **EfficientNet-B4** entraînée via Transfer Learning, optimisée pour minimiser les Faux Négatifs (maximisation du Rappel).

---

## 📚 Documentation

| Document | Contenu |
|---|---|
| [DOCUMENTATION.md](DOCUMENTATION.md) | Doc technique complète : problème médical, données, architecture, protocole, métriques, **limites cliniques** |
| [pneumonia_detection_report.md](pneumonia_detection_report.md) | Rapport narratif (justifications médicales détaillées) |
| [dataset_info.md](dataset_info.md) | Obtention et préparation du dataset Chest X-Ray |

---

## 📸 Aperçu de l'Application

##### Page 1 Tableau de bord du modèle entrainé
![Modèle et Performances](datas/pneumonie_app_01.png)
*Visualisation des courbes d'apprentissage, matrice de confusion et rapport d'évaluation.*

##### Page 2 Test et Diagnostic
![Test Images](datas/pneumonie_app_02.png)
*Interface de test permettant de charger une radiographie et d'obtenir un diagnostic instantané.*

---

## 🏗️ Architecture du Projet

Le projet a été restructuré pour être modulaire et facile à maintenir :

```bash
image_detection_pneumonia/
│
├── streamlit_app/             # 🌐 APPLICATION WEB
│   ├── Home.py                # Point d'entrée (Accueil)
│   └── pages/                 # Pages de l'application
│       ├── 1_📊_Modèle_et_Performances.py
│       └── 2_🩺_Test_Images.py
│
├── train_pneumonia_pytorch.py # 🧠 MOTEUR D'ENTRAÎNEMENT (Script principal)
├── artefacts_pneumonia.py     # 🎨 VISUALISATION & SAUVEGARDES (Librairie)
│
├── datas/                     # 📂 DONNÉES (Non versionné)
│   └── chest_xray/            # (train/val/test)
│
├── modèles/                   # 💾 POIDS DES MODÈLES (.pth)
└── pneumonia_results/         # 📈 RAPPORTS & GRAPHIQUES (Par date)
```

---

## ⚡ Installation

### 1. Pré-requis
*   Python 3.9+ (Sur Ubuntu/WSL : `sudo apt install python3-venv`)
*   WSL2 (Windows Subsystem for Linux) ou Linux natif.
*   Carte Graphique NVIDIA recommandée (CUDA activé) pour l'entraînement.

### 2. Cloner et Configurer l'environnement

```bash

uv init
uv venv img_pneuno_detection_env --python 3.12
img_pneuno_detection_env\Scripts\activate
uv add -r requirements.txt

# Création de l'environnement virtuel
python3 -m venv image_detection_pneumonia_env

# Activation (Linux/WSL)
source image_detection_pneumonia_env/bin/activate

# Installation des dépendances
pip install -r requirements.txt
```

---

## 🚀 Utilisation

### 🌐 Lancer l'Application Web (Streamlit)
C'est la méthode recommandée pour visualiser les performances et tester le modèle.

```bash
streamlit run streamlit_app/Home.py
```
*L'application s'ouvrira automatiquement dans votre navigateur.*

### 🧠 Lancer un Entraînement (Ligne de Commande)
Si vous préférez entraîner sans interface graphique :

```bash
python train_pneumonia_pytorch.py
```
*Le script va générer un nouveau modèle dans `modèles/` et les graphiques dans `pneumonia_results/`.*

---

## 📊 Performance et Métriques

Le modèle sépare l'entraînement en deux phases :
1.  **Phase 1 (Frozen)** : Adaptation du classifieur uniquement.
2.  **Phase 2 (Fine-Tuning)** : Ajustement fin de tout le réseau à faible taux d'apprentissage.

**Objectif Prioritaire : LE RAPPEL (Recall)**
En médecine, il est plus grave de rater un malade (Faux Négatif) que d'alerter un patient sain (Faux Positif). Nos poids de classes (`pos_weight`) sont ajustés pour favoriser la sensibilité du modèle.

> ⚠️ **À noter** : le biais vers le rappel provient de `pos_weight` ; le **seuil de décision reste fixé à 0,5** dans le code. Un réglage explicite du seuil n'est pas implémenté (voir [DOCUMENTATION.md §8](DOCUMENTATION.md)).

### ⚙️ Hyperparamètres clés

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

> Détail du protocole et des choix : [DOCUMENTATION.md](DOCUMENTATION.md).

---

## 📄 Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| PyTorch / torchvision | Deep learning + EfficientNet-B4 | BSD-3-Clause |
| scikit-learn | Métriques (recall, ROC/AUC) | BSD-3-Clause |
| matplotlib / seaborn | Graphiques | matplotlib / BSD-3-Clause |
| Streamlit | Interface web | Apache-2.0 |
| Pillow / NumPy / tqdm | Images / calcul / progression | HPND / BSD / MPL-2.0 |
| Dataset Chest X-Ray (Pneumonia) | Données | CC BY 4.0 (Mendeley) — *à confirmer* |
| **Ce projet** | Code | MIT — Copyright (c) 2026 floSa |

