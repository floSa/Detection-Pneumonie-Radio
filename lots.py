"""Découpage apprentissage / validation par patient.

Un patient a souvent plusieurs radios : si elles se répartissent entre apprentissage
et validation, la validation mesure la mémoire du modèle, pas sa capacité à généraliser.
"""
import os
import random
import re
from collections import defaultdict


def cle_patient(chemin):
    """Identifiant de patient lu dans le nom du fichier (jeu Kermany, version Kaggle).

    PNEUMONIA : `person12_virus_34.jpeg` -> patient 12 (bactérie et virus confondus,
    par prudence). NORMAL : `IM-0115-0001.jpeg` -> IM-0115. Nom inconnu : l'image
    forme son propre groupe.
    """
    classe = os.path.basename(os.path.dirname(chemin))
    nom = os.path.basename(chemin)
    trouve = re.match(r"person(\d+)_", nom) or re.match(r"((?:NORMAL2-)?IM-\d+)-", nom)
    return f"{classe}:{trouve.group(1) if trouve else nom}"


def separer_par_patient(echantillons, part_val=0.15, seed=42):
    """Sépare des paires (chemin, classe) en (apprentissage, validation).

    Chaque classe garde environ `part_val` de ses images en validation, et aucun
    patient n'est des deux côtés.
    """
    patients = defaultdict(lambda: defaultdict(list))
    for chemin, classe in echantillons:
        patients[classe][cle_patient(chemin)].append((chemin, classe))

    hasard = random.Random(seed)
    apprentissage, validation = [], []
    for classe in sorted(patients):
        cles = sorted(patients[classe])
        hasard.shuffle(cles)
        visee = part_val * sum(len(images) for images in patients[classe].values())
        prises = 0
        for cle in cles:
            if prises < visee:
                validation += patients[classe][cle]
                prises += len(patients[classe][cle])
            else:
                apprentissage += patients[classe][cle]
    return apprentissage, validation
