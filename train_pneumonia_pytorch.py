import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.cuda.amp import GradScaler, autocast # Optimisation pour RTX série 30xx/40xx
from datetime import datetime

# Import de nos artefacts pour la visualisation & sauvegarde
import artefacts_pneumonia as art
from lots import separer_par_patient

# ==========================================
# 1. UTILS & REPRODUCTIBILITÉ
# ==========================================

def set_seed(seed=42):
    """
    Fixe toutes les graines aléatoires pour garantir que
    les résultats soient reproductibles d'un lancement à l'autre.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"🌱 Seed set to {seed}")

def get_mean_std(loader):
    """
    Parcourt le DataLoader pour calculer la moyenne et l'écart-type
    réels des pixels du dataset. Indispensable pour des images médicales (N&B).
    """
    channels_sum, channels_squared_sum, num_batches = 0, 0, 0
    
    for data, _ in loader:
        # data shape: [Batch, Channel, Height, Width]
        channels_sum += torch.mean(data, dim=[0, 2, 3])
        channels_squared_sum += torch.mean(data**2, dim=[0, 2, 3])
        num_batches += 1
    
    mean = channels_sum / num_batches
    std = (channels_squared_sum / num_batches - mean ** 2) ** 0.5
    
    return mean.tolist(), std.tolist()

# ==========================================
# 2. DÉFINITION DU MODÈLE
# ==========================================


# ==========================================
# 3. MOTEUR D'ENTRAÎNEMENT (TRAINING ENGINE)
# ==========================================

class EarlyStopping:
    """Arrête l'entraînement si la loss ne s'améliore plus."""
    def __init__(self, patience=5, min_delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device, save_path):
    """
    Boucle principale d'entraînement.
    Intègre 'autocast' et 'GradScaler' pour la gestion de la mémoire (Mixed Precision).
    """
    # Import local des métriques pour éviter les dépendances circulaires ou redondantes
    from sklearn.metrics import precision_score, recall_score
    
    history = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': [], 
               'precision': [], 'val_precision': [], 'recall': [], 'val_recall': []}
    
    early_stopping = EarlyStopping(patience=5, path=save_path)
    # Réduit le LR si la validation stagne pendant 3 époques
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=3)
    
    # Scaler pour le float16 (Mixed Precision)
    scaler = GradScaler()

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        all_preds, all_labels = [], []

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            
            optimizer.zero_grad()

            # Mixed Precision Context
            with autocast(): 
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            # Backward pass optimisé
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Stats
            running_loss += loss.item() * inputs.size(0)
            preds = torch.sigmoid(outputs) > 0.5
            running_corrects += torch.sum(preds == labels.data)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        
        # --- VALIDATION PHASE ---
        val_loss, val_acc, val_preds, val_labels, _ = evaluate_loop(model, val_loader, criterion, device)

        print(f'   Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

        # --- UPDATE HISTORY ---
        history['loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['accuracy'].append(epoch_acc.item())
        history['val_accuracy'].append(val_acc.item())
        
        # Métriques Sklearn
        history['precision'].append(precision_score(all_labels, all_preds, zero_division=0))
        history['val_precision'].append(precision_score(val_labels, val_preds, zero_division=0))
        history['recall'].append(recall_score(all_labels, all_preds, zero_division=0))
        history['val_recall'].append(recall_score(val_labels, val_preds, zero_division=0))

        # --- CHECKPOINTS & SCHEDULER ---
        scheduler.step(val_loss)
        early_stopping(val_loss, model)
        
        if early_stopping.early_stop:
            print("🛑 Early stopping triggered")
            # Recharge les meilleurs poids avant de quitter
            model.load_state_dict(torch.load(save_path, weights_only=True))
            break
            
    # Assure de retourner le modèle avec les meilleurs poids (pas ceux de la dernière époque)
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, weights_only=False))
        
    return history

def evaluate_loop(model, loader, criterion, device):
    """
    Fonction générique pour évaluer le modèle sur un DataLoader (Val ou Test).
    Retourne (loss, acc, preds, labels, probs).
    """
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            
            with autocast():
                outputs = model(inputs)
                if criterion:
                    loss = criterion(outputs, labels)
                    running_loss += loss.item() * inputs.size(0)

            probs = torch.sigmoid(outputs)
            preds = probs > 0.5
            if labels is not None:
                running_corrects += torch.sum(preds == labels.data)
                all_labels.extend(labels.cpu().numpy())
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    if criterion and loader.dataset:
        loss = running_loss / len(loader.dataset)
        acc = running_corrects.double() / len(loader.dataset)
    else:
        loss, acc = 0.0, 0.0
        
    return loss, acc, all_preds, all_labels, all_probs

def poids_positif(targets):
    """`pos_weight` de la perte : négatifs / positifs, soit ici NORMAL / PNEUMONIA.

    Il multiplie la perte des PNEUMONIA, qui sont majoritaires : il vaut environ
    0,35 et fait peser les deux classes autant l'une que l'autre. Ce n'est PAS un
    réglage du rappel : en dessous de 1, il le fait baisser au profit de la
    précision (documentation de BCEWithLogitsLoss). Le compromis entre patients
    manqués et fausses alertes se règle avec le seuil de décision.
    """
    return targets.count(0) / targets.count(1)

# ==========================================
# 4. EXECUTION SCRIPT
# ==========================================

def main(data_dir='datas/chest_xray', img_size=380, epochs_phase_1=20, epochs_phase_2=10,
         seed=42, batch_size=16, num_workers=2):
    # CONFIGURATION (paramètres de main() : essais, autres graines, carte partagée)
    IMG_SIZE = img_size
    BATCH_SIZE = batch_size
    EPOCHS_PHASE_1 = epochs_phase_1
    EPOCHS_PHASE_2 = epochs_phase_2
    LEARNING_RATE = 0.0001
    CLASSES = ['NORMAL', 'PNEUMONIA']
    DATA_DIR = data_dir
    
    # DATES & CHEMINS
    current_date = art.get_current_date_str()
    MODELS_ROOT = './modèles'
    RESULTS_ROOT = './pneumonia_results'
    RESULTS_DIR = os.path.join(RESULTS_ROOT, current_date)
    
    MODEL_FILENAME = f"{current_date}_pneumonia_model_b4.pth"
    MODEL_SAVE_PATH = os.path.join(MODELS_ROOT, MODEL_FILENAME)
    
    os.makedirs(MODELS_ROOT, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Starting Training Pipeline on {DEVICE}")
    print(f"📁 Saving models to: {MODELS_ROOT}")
    print(f"📊 Saving results to: {RESULTS_DIR}")

    set_seed(seed)

    # 1. DATA LOADING
    print("⏳ Loading Data...")
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')

    # Le dossier val/ du jeu Kaggle n'a que 16 images : trop peu pour choisir un
    # modèle. On le réunit à train/ et on en retire 15 % des patients pour valider.
    # Le jeu test/ reste intact.
    pool = datasets.ImageFolder(TRAIN_DIR).samples + datasets.ImageFolder(VAL_DIR).samples
    train_samples, val_samples = separer_par_patient(pool, part_val=0.15, seed=42)
    print(f"   Apprentissage : {len(train_samples)} images | Validation : {len(val_samples)} images")

    def jeu(samples, transform):
        dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
        dataset.samples = dataset.imgs = samples
        dataset.targets = [label for _, label in samples]
        return dataset

    # Moyenne et écart-type calculés sur les seules images d'apprentissage
    temp_loader = DataLoader(jeu(train_samples, transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])), batch_size=64, num_workers=2)
    norm_mean, norm_std = get_mean_std(temp_loader)
    print(f"   Mean: {norm_mean} | Std: {norm_std}")

    # Transforms
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(12),
        transforms.ColorJitter(contrast=0.2, brightness=0.1),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    val_test_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    train_loader = DataLoader(jeu(train_samples, train_transforms), 
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(jeu(val_samples, val_test_transforms), 
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(datasets.ImageFolder(TEST_DIR, transform=val_test_transforms), 
                             batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Équilibrage des classes (voir poids_positif)
    pos_weight = torch.tensor([poids_positif(train_loader.dataset.targets)]).to(DEVICE)
    print(f"⚖️ Pos Weight: {pos_weight.item():.2f}")

    # 2. MODEL SETUP & PHASE 1
    model = art.create_model(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n" + "="*40 + "\n 🏁 PHASE 1: Frozen Base \n" + "="*40)
    temp_ckpt_ph1 = os.path.join(MODELS_ROOT, f"{current_date}_checkpoint_phase1.pth")
    
    history1 = train_model(
        model, train_loader, val_loader, criterion, optimizer, 
        num_epochs=EPOCHS_PHASE_1, device=DEVICE, save_path=temp_ckpt_ph1
    )

    # 3. PHASE 2 (FINE-TUNING)
    print("\n" + "="*40 + "\n 🔓 PHASE 2: Fine-Tuning \n" + "="*40)
    
    # Unfreeze
    for param in model.features.parameters():
        param.requires_grad = True
    
    # Lower LR
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    
    history2 = train_model(
        model, train_loader, val_loader, criterion, optimizer, 
        num_epochs=EPOCHS_PHASE_2, device=DEVICE, save_path=MODEL_SAVE_PATH 
    )

    # Le prétraitement voyage avec le modèle : l'application le relit.
    with open(art.chemin_reglages(MODEL_SAVE_PATH), 'w', encoding='utf-8') as f:
        json.dump({"img_size": IMG_SIZE, "mean": norm_mean, "std": norm_std}, f)

    # 4. EVALUATION & SAVING
    print("\n📊 Generating Reports...")
    
    # Combine Histories
    full_history = {}
    for key in history1:
        full_history[key] = history1[key] + history2[key]
    
    # Save plots using artefacts module
    art.plot_training_history(full_history, save_dir=RESULTS_DIR, history_phase1=history1)
    
    # Final Test Eval
    print("🧪 Running Test Set Evaluation...")
    # Recharge le meilleur modèle final
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, weights_only=False))
    
    _, _, _, y_true, y_probs = evaluate_loop(model, test_loader, criterion, DEVICE)
    y_pred = [1 if p > 0.5 else 0 for p in y_probs]
    
    # Save Reports
    auc_score = art.save_evaluation_report(
        y_true, y_pred, y_probs, 
        classes=CLASSES, 
        save_dir=RESULTS_DIR,
        filename="evaluation_report.txt"
    )
    
    print(f"\n✅ Training Complete! AUC: {auc_score:.4f}")

if __name__ == "__main__":
    torch.cuda.empty_cache()
    main()