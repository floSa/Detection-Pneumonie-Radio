# Rapport Technique : Détection de Pneumonie par Deep Learning (PyTorch)

**Date :** Janvier 2026
**Architecture :** EfficientNet-B4 (Transfer Learning)
**Framework :** PyTorch

---

## 1. Introduction et Objectif Médical

La pneumonie est une infection respiratoire aiguë affectant les poumons. Le diagnostic standard repose sur l'analyse de radiographies thoraciques (CXR) par des radiologues. Cependant, l'interprétation humaine est sujette à la fatigue, à la variabilité inter-observateur et aux erreurs de diagnostic, particulièrement dans les zones aux ressources médicales limitées.

**L'objectif de ce projet** est de concevoir un système de vision par ordinateur capable d'assister le diagnostic en classifiant les radiographies en deux catégories : **NORMAL** (Sain) et **PNEUMONIA** (Malade).

Une attention critique est portée au **Rappel (Recall)** : dans un contexte médical, il est préférable de générer une fausse alerte (Faux Positif) que de manquer un patient malade (Faux Négatif).

---

## 2. Analyse du Jeu de Données et Prétraitement

### 2.1 Source et Déséquilibre

Le dataset provient du *Guangzhou Women and Children’s Medical Center*.

* **Total images :** 5,856 images JPEG.
* **Répartition :** ~27% Normal / ~73% Pneumonie.

**Problème identifié :** Le fort déséquilibre de classe risque de biaiser le modèle (il pourrait optimiser sa précision en prédisant toujours "Pneumonie").
**Solution technique :** Utilisation d'une **perte pondérée (Weighted Loss)**. Nous calculons un poids `pos_weight` inversement proportionnel à la fréquence des classes pour pénaliser davantage les erreurs sur la classe minoritaire durant l'entraînement.

### 2.2 Redimensionnement Haute Résolution

Contrairement aux approches standards (224x224 px), nous avons opté pour une résolution de **380x380 pixels**.

* **Justification :** Les opacités pulmonaires ("verre dépoli") peuvent être subtiles. Une résolution plus élevée préserve les détails fins et correspond à la résolution native de l'architecture **EfficientNet-B4** choisie.

### 2.3 Normalisation Statistique Personnalisée

Au lieu d'utiliser les statistiques génériques d'ImageNet (basées sur des photos couleur naturelles), nous avons implémenté un calcul dynamique de la moyenne et de l'écart-type sur notre jeu de données radiologiques spécifique.

* **Pourquoi ?** Les rayons X sont monochromes (niveaux de gris) et ont une distribution de pixels très différente des photos de chats ou de voitures. Cette normalisation "sur-mesure" accélère la convergence du réseau.

---

## 3. Stratégie d'Augmentation des Données (Data Augmentation)

Pour prévenir le surapprentissage (overfitting) sur ce dataset de taille modérée, une pipeline d'augmentation stricte a été mise en place via `torchvision.transforms` :

1. **Random Rotation (12°)** : Limitée à 12 degrés pour simuler un mauvais positionnement du patient sans créer d'artefacts anatomiques irréalistes (un patient n'est jamais à 45° sur une table de radio).
2. **Color Jitter (Contraste & Luminosité)** : **Augmentation critique**. La pneumonie se détecte par des différences de contraste dans les tissus mous. Faire varier le contraste rend le modèle robuste aux différentes qualités de capteurs radiologiques.
3. **Random Affine & Horizontal Flip** : Variabilité géométrique standard pour forcer le modèle à apprendre des caractéristiques invariantes.

---

## 4. Architecture du Modèle

Nous utilisons l'architecture **EfficientNet-B4** en mode Transfer Learning.

### 4.1 Pourquoi EfficientNet-B4 ?

La famille EfficientNet utilise une mise à l'échelle composée (Compound Scaling) de la profondeur, de la largeur et de la résolution.

* **B4 vs B0 :** Le modèle B4 est plus profond et large que le B0, capable de capturer des motifs plus complexes.
* **Pré-entraînement :** Les poids sont initialisés avec ceux d'ImageNet, permettant au modèle de disposer déjà de filtres de détection de bords et de textures.

### 4.2 Tête de Classification Personnalisée (Custom Head)

La couche finale originale (1000 classes ImageNet) est remplacée par une structure adaptée à la classification binaire, ajoutée après l'extraction des features (1792 canaux en sortie de B4) :

* **Batch Normalization :** Pour stabiliser les activations internes.
* **Dropout (0.5 puis 0.3) :** Désactive aléatoirement des neurones durant l'entraînement pour forcer la redondance et éviter le surapprentissage.
* **Dense Layers (512 -> 256 -> 1) :** Réduction progressive de la dimensionnalité.
* **Activation de sortie :** Aucune (Logits bruts) car la fonction de perte `BCEWithLogitsLoss` intègre la sigmoïde pour une meilleure stabilité numérique.

---

## 5. Protocole d'Entraînement

L'entraînement est divisé en deux phases distinctes pour préserver les connaissances pré-acquises (Transfer Learning) tout en adaptant le modèle.

### Phase 1 : "Warmup" (Base Gelée)

* **Configuration :** `requires_grad = False` pour tous les étages convolutionnels (EfficientNet). Seule la tête personnalisée est entraînée.
* **Optimiseur :** Adam avec Learning Rate = 1e-4.
* **Objectif :** Aligner les poids aléatoires de la nouvelle tête de classification sans détruire les filtres de feature extraction pré-entraînés par des gradients trop violents (phénomène de "catastrophic forgetting").

### Phase 2 : "Fine-Tuning" (Dégel Complet)

* **Configuration :** Dégel de l'ensemble du réseau (`requires_grad = True`).
* **Optimiseur :** Adam avec Learning Rate réduit = 1e-5.
* **Objectif :** Ajuster très finiment les filtres profonds du réseau pour qu'ils se spécialisent dans les textures spécifiques aux radiographies pulmonaires.

### Mécanismes de Contrôle

* **Early Stopping :** Arrêt de l'entraînement si la perte de validation (`val_loss`) ne diminue plus pendant 5 époques, avec restauration automatique des meilleurs poids.
* **Scheduler (ReduceLROnPlateau) :** Division du Learning Rate par 5 si la perte stagne, permettant de sortir des minimums locaux.

---

## 6. Métriques et Évaluation

L'évaluation finale est réalisée sur le jeu de test isolé (624 images).

### Définitions

* **Accuracy :** Taux global de bonnes réponses.
* **Precision :** Quand le modèle dit "Pneumonie", a-t-il raison ? (Évite les faux positifs).
* **Recall (Sensibilité) :** Parmi tous les vrais malades, combien le modèle en a-t-il trouvé ? (Évite les faux négatifs).
* **F1-Score :** Moyenne harmonique entre Précision et Rappel.
* **AUC (Area Under Curve) :** Capacité du modèle à séparer les classes quel que soit le seuil de décision.

### Analyse de la Matrice de Confusion

La matrice de confusion (sauvegardée dans `results/confusion_matrix.png`) permet de visualiser deux types d'erreurs critiques :

1. **Faux Négatifs (Type II) :** Le modèle prédit "Normal" alors que le patient a une pneumonie. **C'est l'erreur la plus dangereuse.**
2. **Faux Positifs (Type I) :** Le modèle prédit "Pneumonie" sur un patient sain. Cela entraîne des examens complémentaires inutiles mais n'est pas vital.

---

## 7. Reproductibilité et Matériel

* **Matériel :** Entraînement réalisé sur GPU NVIDIA RTX 4060 Ti (16 Go VRAM).
* **Reproductibilité :** Les graines aléatoires (Seeds) pour Python, NumPy et PyTorch ont été fixées à `42` pour garantir que les résultats sont identiques à chaque exécution du code.
* **Sauvegarde :** Le modèle final et complet est exporté au format `.pth` dans le dossier `./modèles`, accompagné d'un rapport textuel complet dans `./pneumonia_results`.