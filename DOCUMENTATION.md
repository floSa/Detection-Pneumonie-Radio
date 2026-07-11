# Documentation technique — Détection de Pneumonie par Deep Learning

Doc technique complète du projet : du problème médical à l'inférence, en passant par
les données, l'architecture, le protocole d'entraînement et l'analyse critique.

Elle **complète** sans les dupliquer :
- [pneumonia_detection_report.md](pneumonia_detection_report.md) — rapport narratif (justifications médicales détaillées) ;
- [dataset_info.md](dataset_info.md) — obtention et préparation du dataset ;
- [README.md](README.md) — vue d'ensemble et démarrage.

Toutes les valeurs ci-dessous sont **lues dans le code** ([`train_pneumonia_pytorch.py`](train_pneumonia_pytorch.py),
[`artefacts_pneumonia.py`](artefacts_pneumonia.py), [`streamlit_app/`](streamlit_app/)).
Ce qui n'est pas déterminable statiquement (valeurs de métriques calculées à
l'exécution) est marqué **`<à confirmer>`**.

---

## 1. Problème médical

Classer une radiographie thoracique (Chest X-Ray, CXR) en deux catégories :
**`NORMAL`** (sain) vs **`PNEUMONIA`** (malade). L'outil vise à **assister** — pas à
remplacer — l'interprétation du radiologue, notamment là où l'accès à l'expertise est
limité.

| Élément | Valeur |
|---|---|
| Type de tâche | Classification binaire d'images |
| Entrée | Radiographie thoracique (JPEG/PNG), convertie en RGB |
| Sortie | Probabilité de pneumonie $\in [0,1]$ (sigmoïde sur logit) |
| Classes | `['NORMAL', 'PNEUMONIA']` (index 0 / 1) |

**Difficulté spécifique** : les opacités pulmonaires (« verre dépoli ») sont parfois
**subtiles** et peu contrastées ; le jeu est fortement **déséquilibré** (~73 % de
pneumonies). L'enjeu clinique impose de **minimiser les Faux Négatifs** (rater un
malade) — voir §8. Détails médicaux : [pneumonia_detection_report.md §1](pneumonia_detection_report.md).

---

## 2. Données & préparation

Source : dataset Kaggle / Mendeley *Chest X-Ray Images (Pneumonia)* (Guangzhou Women
and Children's Medical Center). Détail d'obtention et d'arborescence :
[dataset_info.md](dataset_info.md).

| Split | Images | Rôle |
|---|---|---|
| `train` | 5 216 | Entraînement (déséquilibré ~27 % / ~73 %) |
| `val` | 16 | Validation (early stopping, scheduler) |
| `test` | 624 | Évaluation finale isolée |
| **Total** | **5 856** | ~1,16 Go |

- **Chargement** : `torchvision.datasets.ImageFolder` sur `datas/chest_xray/{train,val,test}`.
- **Normalisation « sur-mesure »** : à l'entraînement, la moyenne et l'écart-type des
  pixels sont **recalculés dynamiquement** sur le train (`get_mean_std`,
  [`train_pneumonia_pytorch.py:33`](train_pneumonia_pytorch.py)) plutôt que d'utiliser
  les statistiques ImageNet — les rayons X sont monochromes et n'ont pas la même
  distribution que des photos naturelles.
- **Déséquilibre** : traité par **perte pondérée** (voir §5), et non par
  ré-échantillonnage.

> ⚠️ **Limite de données** : le split `val` ne contient que **16 images**. Une
> validation aussi petite rend les signaux d'early stopping et de scheduler **très
> bruités** (voir §8).

---

## 3. Prétraitement & augmentation

Pipeline `torchvision.transforms` ([`train_pneumonia_pytorch.py:258`](train_pneumonia_pytorch.py)).

| Étape | Train | Val / Test | Justification |
|---|---|---|---|
| `Resize` | 380×380 | 380×380 | Résolution native d'EfficientNet-B4 ; préserve les opacités fines |
| `RandomRotation(12)` | ✅ | ❌ | Simule un léger mauvais positionnement, sans angle anatomiquement irréaliste |
| `ColorJitter(contrast=0.2, brightness=0.1)` | ✅ | ❌ | Robustesse au contraste (signal clé de la pneumonie) et aux capteurs |
| `RandomHorizontalFlip()` | ✅ | ❌ | Variabilité géométrique |
| `Normalize(mean, std)` | ✅ (stats calculées) | ✅ (stats calculées) | Accélère la convergence |

**Résolution 380×380 plutôt que 224×224** parce que les opacités subtiles se perdent à
basse résolution et que 380 est la taille d'entrée native de B4 ; **limite** : coût
mémoire/temps plus élevé (batch réduit à 16).

---

## 4. Architecture du modèle

**EfficientNet-B4** pré-entraîné ImageNet en *transfer learning*, tête de classification
remplacée ([`artefacts_pneumonia.py:19`](artefacts_pneumonia.py)).

- **Backbone** : `models.efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT)`,
  sortie de features à **1 792 canaux**.
- **Tête personnalisée** (`nn.Sequential`) :

```text
BatchNorm1d(1792)
Dropout(0.5)
Linear(1792 → 512) + ReLU
BatchNorm1d(512)
Dropout(0.4)
Linear(512 → 256) + ReLU
Dropout(0.3)
Linear(256 → 1)          # logit brut, PAS de sigmoïde ici
```

**Sortie en logit brut plutôt que sigmoïde** parce que la perte `BCEWithLogitsLoss`
intègre la sigmoïde de façon numériquement stable (log-sum-exp) ; la sigmoïde n'est
appliquée qu'à l'inférence (`torch.sigmoid`).

**EfficientNet-B4 plutôt que B0** : compound scaling (profondeur/largeur/résolution)
plus élevé, capable de motifs plus complexes ; **limite** : plus lourd à entraîner.
Justification médicale complète : [pneumonia_detection_report.md §4](pneumonia_detection_report.md).

---

## 5. Protocole d'entraînement

Entraînement en **deux phases** ([`train_pneumonia_pytorch.py:215`](train_pneumonia_pytorch.py)),
pour ne pas détruire les filtres pré-entraînés par des gradients trop violents
(*catastrophic forgetting*).

| Hyperparamètre | Phase 1 (Warmup) | Phase 2 (Fine-Tuning) |
|---|---|---|
| Backbone | Gelé (`requires_grad=False`) | Dégelé (`requires_grad=True`) |
| Couches entraînées | Tête seule | Réseau complet |
| Optimiseur | Adam, LR = **1e-4** | Adam, LR = **1e-5** |
| Époques max | **20** | **10** |

**Paramètres communs** :

| Paramètre | Valeur | Source |
|---|---|---|
| Taille d'image | 380×380 | `IMG_SIZE` |
| Taille de batch | 16 | `BATCH_SIZE` |
| Perte | `BCEWithLogitsLoss(pos_weight)` | classification binaire déséquilibrée |
| `pos_weight` | `count_normal / count_pneumonia` (calculé) | pénalise plus la classe minoritaire |
| Mixed Precision | `autocast` + `GradScaler` (AMP) | mémoire GPU (RTX 30xx/40xx) |
| Early Stopping | patience **5**, restauration des meilleurs poids | `EarlyStopping` |
| Scheduler | `ReduceLROnPlateau(mode='min', factor=0.2, patience=3)` | sortie de plateau |
| Seed | 42 (Python / NumPy / PyTorch / cuDNN déterministe) | reproductibilité |

**Perte pondérée plutôt que ré-échantillonnage** parce qu'elle est simple et ne
dupliquerait pas d'images ; **limite** : `pos_weight` biaise vers le rappel mais ne
garantit pas un rappel maximal (voir §8).

> Fonction de perte, pour un logit $z$ et un label $y \in \{0,1\}$ :
> $$\mathcal{L} = -\,w_{pos}\, y \log \sigma(z) - (1-y)\log\bigl(1-\sigma(z)\bigr),\quad \sigma(z)=\frac{1}{1+e^{-z}}$$

---

## 6. Inférence

Deux points d'entrée exploitent le modèle sauvegardé (`modèles/*.pth`) :

| Contexte | Fichier | Seuil de décision |
|---|---|---|
| Application web (diagnostic) | [`streamlit_app/pages/2_🩺_Test_Images.py`](streamlit_app/pages/2_🩺_Test_Images.py) | `proba > 0.5` |
| Évaluation batch (test) | [`train_pneumonia_pytorch.py:332`](train_pneumonia_pytorch.py) | `p > 0.5` |

Pipeline d'inférence web : conversion RGB → `Resize(380)` → `ToTensor` → `Normalize` →
`sigmoid(logit)` → seuil 0,5 → carte de résultat (probabilité + niveau de confiance).

> ⚠️ **Incohérence lue dans le code** : l'application web normalise avec les
> **statistiques ImageNet** (`NORM_MEAN = [0.485, 0.456, 0.406]`,
> `NORM_STD = [0.229, 0.224, 0.225]`,
> [`2_🩺_Test_Images.py:20`](streamlit_app/pages/2_🩺_Test_Images.py)), alors que
> l'entraînement utilise les **statistiques recalculées sur les radios** (§2). Le
> décalage de normalisation entre entraînement et inférence peut **dégrader les
> prédictions** de l'app par rapport à l'évaluation `test`. À corriger (voir §11).

---

## 7. Métriques & évaluation

Évaluation finale sur le jeu `test` (624 images), rapport généré par
`save_evaluation_report` ([`artefacts_pneumonia.py:170`](artefacts_pneumonia.py)) :
`evaluation_report.txt`, `confusion_matrix.png`, `roc_curve.png`, `training_history.png`
dans `pneumonia_results/<date>/`.

| Métrique | Définition | Enjeu médical |
|---|---|---|
| Accuracy | Taux global de bonnes réponses | Trompeuse sur données déséquilibrées |
| Precision | Parmi les « pneumonie » prédites, part de vrais malades | Limite les fausses alertes |
| **Recall (sensibilité)** | Parmi les vrais malades, part détectée | **Métrique critique** (Faux Négatifs) |
| F1-Score | Moyenne harmonique precision/recall | Compromis |
| AUC | Séparation des classes indépendamment du seuil | Qualité intrinsèque du classifieur |

> $$\text{Recall} = \frac{VP}{VP+FN}, \qquad \text{Precision} = \frac{VP}{VP+FP}, \qquad F_1 = 2\cdot\frac{P\cdot R}{P+R}$$

**Valeurs numériques (accuracy, recall, F1, AUC)** : `<à confirmer>` — calculées à
l'exécution et écrites dans `pneumonia_results/<date>/evaluation_report.txt` ; aucun
run n'est versionné dans le dépôt.

---

## 8. Analyse critique & limites cliniques

Lecture honnête, sans survendre :

- **Objectif « rappel » vs seuil réel** ⚠️ : le README et le rapport annoncent un
  **seuil de décision ajusté** pour maximiser le rappel, mais le code applique un
  **seuil fixe à 0,5** partout. Seul `pos_weight` biaise l'apprentissage vers le
  rappel. Un vrai réglage de seuil (p. ex. sur la courbe ROC / Youden) **n'est pas
  implémenté**. → `<à confirmer>` si un réglage manuel a été fait hors code.
- **Validation minuscule (16 images)** : early stopping et scheduler s'appuient sur une
  `val_loss` très instable ; le meilleur checkpoint peut être choisi sur du bruit.
- **Normalisation incohérente à l'inférence web** (§6) : risque de dégradation des
  prédictions dans l'application par rapport aux métriques `test`.
- **Biais de population** : dataset pédiatrique (enfants de 1 à 5 ans, Guangzhou). La
  généralisation à des adultes ou à d'autres appareils/protocoles radiologiques n'est
  **pas garantie**.
- **Pas de calibration ni d'explicabilité** : la « confiance » affichée est la
  probabilité brute (non calibrée) ; aucune carte d'attention (Grad-CAM) n'explique la
  décision — frein à l'acceptabilité clinique.
- **Statut réglementaire** : outil de démonstration/assistance, **non certifié**
  dispositif médical. Aucune décision clinique ne doit reposer dessus seul.

---

## 9. Hypothèses & choix délibérés

| Choix | Retenu | Plutôt que | Parce que |
|---|---|---|---|
| Backbone | EfficientNet-B4 | B0 / ResNet | Compound scaling + résolution 380 native |
| Résolution | 380×380 | 224×224 | Opacités subtiles préservées |
| Normalisation (train) | Stats recalculées | Stats ImageNet | Radios monochromes |
| Déséquilibre | `pos_weight` | Oversampling | Simple, sans duplication d'images |
| Sortie | Logit + `BCEWithLogitsLoss` | Sigmoïde + BCE | Stabilité numérique |
| Entraînement | 2 phases (freeze → fine-tune) | Fine-tune direct | Évite le *catastrophic forgetting* |

---

## 10. Pipeline d'exécution

```text
datas/chest_xray/          (dataset Kaggle, non versionné)
        │
        ▼
get_mean_std()             calcul mean/std sur le train
        │
        ▼
DataLoaders                train (augmenté) / val / test
        │
        ▼
create_model()             EfficientNet-B4 + tête custom
        │
        ▼
Phase 1 (tête, 20 ép.) ──► Phase 2 (réseau complet, 10 ép.)
        │
        ▼
évaluation test (624 img)  + rapports/plots
        │
        ▼
modèles/<date>_pneumonia_model_b4.pth
pneumonia_results/<date>/{training_history,confusion_matrix,roc_curve}.png + evaluation_report.txt
        │
        ▼
Streamlit : diagnostic sur nouvelle radio
```

Lancement : voir [README.md — Utilisation](README.md#-utilisation).

> Note : un notebook [`pneumonia_detection_colab.ipynb`](pneumonia_detection_colab.ipynb)
> fournit une **variante d'entraînement dans le cloud (Colab)**. Son contenu détaillé
> n'a pas été ré-audité ici — se référer au script `train_pneumonia_pytorch.py` comme
> source faisant foi.

---

## 11. Améliorations possibles (non implémentées)

| Piste | Bénéfice attendu |
|---|---|
| Aligner la normalisation de l'app web sur les stats d'entraînement (ou figer les stats dans le `.pth`) | Corrige l'incohérence du §6 |
| Réglage explicite du seuil de décision (Youden / cible de rappel) | Rappel réellement maximisé comme annoncé |
| Grad-CAM sur la radio | Explicabilité, acceptabilité clinique |
| Validation croisée ou split `val` plus large | Signaux d'early stopping fiables |
| Calibration des probabilités (Platt / isotonique) | « Confiance » affichée fiable |
| Test sur données adultes / multi-centres | Vérifier la généralisation |

---

## Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| PyTorch (`torch` 2.4.0) | Framework deep learning | BSD-3-Clause |
| torchvision (0.19.0) | Modèles (EfficientNet-B4), transforms | BSD-3-Clause |
| scikit-learn | Métriques (precision, recall, ROC/AUC) | BSD-3-Clause |
| matplotlib / seaborn | Graphiques (historique, matrice, ROC) | matplotlib / BSD-3-Clause |
| NumPy | Calcul numérique | BSD-3-Clause |
| Pillow | Lecture d'images | HPND (MIT-like) |
| Streamlit | Interface web | Apache-2.0 |
| tqdm | Barres de progression | MPL-2.0 / MIT |
| Dataset Chest X-Ray (Pneumonia) | Données | CC BY 4.0 (Mendeley) — `<à confirmer>` |
| Poids EfficientNet-B4 (ImageNet) | Pré-entraînement | BSD-3-Clause (torchvision) |
| **Ce projet** | Code | MIT — Copyright (c) 2026 floSa |

> Aucun fichier `LICENSE` n'est présent dans le dépôt. En proposer un (MIT) sur demande.
