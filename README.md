# 🫁 Détection de Pneumonie par Deep Learning (IA)

![Badge PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Badge Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Badge Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

Ce projet est une application d'Intelligence Artificielle conçue pour **assister le diagnostic médical**. Elle analyse des radiographies thoraciques (Chest X-Ray) pour détecter la présence de foyers infectieux caractéristiques de la **Pneumonie**.

Le modèle repose sur une architecture **EfficientNet-B4** entraînée via Transfer Learning, optimisée pour minimiser les Faux Négatifs (maximisation du Rappel).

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
En médecine, il est plus grave de rater un malade (Faux Négatif) que d'alerter un patient sain (Faux Positif). Notre seuil de décision et nos poids de classes sont ajustés pour favoriser la sensibilité du modèle.

