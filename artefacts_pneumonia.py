import json
import math
import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from datetime import datetime

# ==========================================
# GESTION DES FICHIERS & MODÈLES
# ==========================================

# ==========================================
# GESTION DU MODÈLE (ARCHITECTURE)
# ==========================================

def create_model(device, num_classes=1, pretrained=True):
    """
    Charge EfficientNet-B4 pré-entraîné et remplace la tête de classification.
    """
    print("🏗️ Building EfficientNet-B4 model...")
    # Poids ImageNet (téléchargés au premier usage) pour entraîner ; inutiles
    # pour l'inférence, où les poids du fichier .pth remplacent tout.
    weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b4(weights=weights)
    
    # On gèle (freeze) toute la partie extraction de features
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Construction de la nouvelle tête de classification (Classifier)
    # EfficientNet-B4 sort 1792 features avant le classifier
    num_ftrs = model.classifier[1].in_features 
    
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(num_ftrs),
        nn.Dropout(0.5),            # Fort dropout pour éviter l'overfitting
        nn.Linear(num_ftrs, 512),   # Couche intermédiaire large
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(0.4),
        nn.Linear(512, 256),        # Couche intermédiaire fine
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes) # Sortie (Logits)
    )
    
    return model.to(device)

# Moyenne et écart-type mesurés sur les radios d'apprentissage pour les modèles
# antérieurs au fichier de réglages (sortie du notebook du 2026-01-19).
REGLAGES_PAR_DEFAUT = {"img_size": 380, "mean": [0.4823] * 3, "std": [0.2367] * 3}

def chemin_reglages(model_path):
    """`modèles/x.pth` -> `modèles/x.json`."""
    return os.path.splitext(model_path)[0] + ".json"

def charger_reglages(model_path):
    """Prétraitement à appliquer avec ce modèle : le même qu'à son entraînement."""
    chemin = chemin_reglages(model_path)
    if not os.path.exists(chemin):
        return REGLAGES_PAR_DEFAUT
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)

def get_current_date_str():
    """Retourne la date du jour formatée YYYY_MM_DD."""
    return datetime.now().strftime('%Y_%m_%d')

def save_model(model, directory, filename=None):
    """
    Sauvegarde le modèle avec un nom standardisé YYYY_MM_DD.
    Si filename n'est pas fourni, génère un nom par défaut.
    """
    os.makedirs(directory, exist_ok=True)
    
    if filename is None:
        filename = f"{get_current_date_str()}_pneumonia_model.pth"
        
    save_path = os.path.join(directory, filename)
    torch.save(model.state_dict(), save_path)
    print(f"✅ Modèle sauvegardé : {save_path}")
    return save_path

# ==========================================
# VISUALISATION (PLOT & DISPLAY)
# ==========================================

def plot_training_history(history, save_dir=None, history_phase1=None, display=False):
    """
    Génère et affiche/sauvegarde les graphiques d'évolution de l'entraînement.
    Retourne l'objet Figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ['accuracy', 'loss', 'precision', 'recall']
    
    for i, metric in enumerate(metrics):
        ax = axes[i // 2, i % 2]
        
        # Données Phase 1 + Phase 2 (si concaténées) ou juste unique
        ax.plot(history[metric], label='Train', linewidth=2)
        ax.plot(history[f'val_{metric}'], label='Validation', linewidth=2)
        
        # Barre verticale pour marquer le début du Fine-Tuning si fourni
        if history_phase1:
            ax.axvline(x=len(history_phase1[metric])-1, color='r', linestyle='--', label='Fine-tune start')
            
        ax.set_title(f'Model {metric.capitalize()}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(path, dpi=150)
        print(f"📊 Graphique sauvegardé : {path}")

    if display:
        plt.show()
    else:
        plt.close(fig) # Ferme pour libérer la mémoire si pas d'affichage
        
    return fig

def plot_confusion_matrix(y_true, y_pred, classes, save_dir=None, display=False):
    """
    Génère la matrice de confusion. Retourne l'objet Figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'confusion_matrix.png')
        plt.savefig(path, dpi=150)
        print(f"📊 Graphique sauvegardé : {path}")
        
    if display:
        plt.show()
    else:
        plt.close(fig)
        
    return fig

def plot_roc_curve(y_true, y_probs, save_dir=None, display=False):
    """
    Génère la courbe ROC et calcule l'AUC. Retourne l'objet Figure et le score AUC.
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    fig = plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'roc_curve.png')
        plt.savefig(path, dpi=150)
        print(f"📊 Graphique sauvegardé : {path}")

    if display:
        plt.show()
    else:
        plt.close(fig)
        
    return fig, roc_auc

def intervalle_wilson(succes, total, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion (méthode de Wilson)."""
    if total == 0:
        return 0.0, 1.0
    p = succes / total
    centre = p + z * z / (2 * total)
    marge = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - marge) / (1 + z * z / total), (centre + marge) / (1 + z * z / total)

def save_evaluation_report(y_true, y_pred, y_probs, classes, save_dir, filename=None):
    """
    Génère un rapport complet (TXT + PNGs) en appelant les fonctions de plot.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    if filename is None:
        filename = "evaluation_report.txt"

    # --- 1. Plots Graphiques ---
    # On force display=False car c'est une fonction de sauvegarde batch pour le script d'entraînement
    plot_confusion_matrix(y_true, y_pred, classes, save_dir=save_dir, display=False)
    _, roc_auc = plot_roc_curve(y_true, y_probs, save_dir=save_dir, display=False)
    
    # --- 2. Calcul des métriques texte ---
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificite = tn / (tn + fp) if tn + fp else 0.0
    sens_bas, sens_haut = intervalle_wilson(tp, tp + fn)
    spec_bas, spec_haut = intervalle_wilson(tn, tn + fp)
    triviale = (tp + fn) / (tn + fp + fn + tp)

    # --- 3. Sauvegarde rapport texte ---
    report_path = os.path.join(save_dir, filename)
    with open(report_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("    PNEUMONIA DETECTION - EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Date:      {get_current_date_str()}\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f} (sensibilité, IC 95 % {sens_bas:.3f}-{sens_haut:.3f})\n")
        f.write(f"Specificity: {specificite:.4f} (IC 95 % {spec_bas:.3f}-{spec_haut:.3f})\n")
        f.write(f"F1-Score:  {f1:.4f}\n")
        f.write(f"AUC:       {roc_auc:.4f}\n\n")
        f.write(f"Malades manqués : {fn} sur {tp + fn} | Fausses alertes : {fp} sur {tn + fp}\n")
        f.write(f"Repère : répondre toujours PNEUMONIA donne {triviale:.4f} d'accuracy.\n")
        f.write("Seuil de décision : 0,5, non réglé sur la validation.\n")
        f.write("Intervalles calculés image par image (plusieurs par patient) : optimistes.\n")
        f.write("Ce n'est pas un outil médical.\n\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("-" * 40 + "\n")
        f.write(classification_report(y_true, y_pred, target_names=classes))
    
    print(f"📄 Rapport texte sauvegardé : {report_path}")
    return roc_auc