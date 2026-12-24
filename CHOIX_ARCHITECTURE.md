# Choix d'architecture

## Le besoin

Apprendre à classer des images avec peu de données (environ 5 200 radios, deux classes), sur
une seule machine avec une carte grand public, et pouvoir essayer le résultat à l'écran.
Ce n'est pas un besoin médical.

## Les solutions possibles

| Solution | Pour | Contre |
|---|---|---|
| Petit réseau écrit et entraîné de zéro | Simple, pédagogique | Peu de données : généralise mal |
| Réseau pré-entraîné sur ImageNet puis ajusté (EfficientNet, ResNet, DenseNet) | Marche avec quelques milliers d'images, outillé dans torchvision | ImageNet ne contient pas de radios |
| Réseau pré-entraîné sur des radios (par exemple [TorchXRayVision](https://github.com/mlmed/torchxrayvision)) | Point de départ plus proche du sujet | Bibliothèque et formats d'entrée à apprendre |
| Modèle généraliste image et texte, sans entraînement | Rien à entraîner | Lourd, difficile à évaluer finement |

## Retenu

**EfficientNet-B4 pré-entraîné sur ImageNet, ajusté en deux phases.**

- Le transfert évite d'avoir à apprendre les formes de base avec si peu d'images.
- EfficientNet règle ensemble profondeur, largeur et résolution
  ([Tan et Le, 2019](https://arxiv.org/abs/1905.11946)) ; la version B4 travaille en
  [380 x 380](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b4.html),
  ce qui garde plus de détail que 224 x 224.
- Geler le réseau pendant la première phase évite que la tête, encore aléatoire, abîme les
  poids appris.

Aucune comparaison avec B0, ResNet ou un réseau pré-entraîné sur des radios n'a été faite
dans ce dépôt : **B4 est un choix raisonnable, pas un choix prouvé**.

Pour le reste :

| Choix | Retenu | Plutôt que | Parce que |
|---|---|---|---|
| Déséquilibre des classes | Poids dans la perte | Sur-échantillonnage | Une ligne, aucune image dupliquée |
| Validation | 15 % des patients | Les 16 images de `val/` | Une validation de 16 images ne départage rien |
| Interface | Streamlit | API et front | Une page suffit pour essayer une image |

## Ce qui ferait changer

- **Un réseau à base ResNet-18 ou B0 fait aussi bien** (à mesurer en premier) : le prendre,
  il est plus rapide et tient sans carte graphique.
- **Des radios d'une autre origine** (adultes, autre hôpital) : partir d'un réseau
  pré-entraîné sur des radios et évaluer par hôpital.
- **Plusieurs maladies** : sortie à plusieurs étiquettes et autre jeu de données.
- **Un usage réel auprès de patients** : hors de portée de ce projet. Il faudrait un essai
  clinique et le [règlement 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj), pas un
  meilleur réseau.
