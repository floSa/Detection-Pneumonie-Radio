import streamlit as st
import os
import sys
import time

# --- SETUP PATHS ---
# On est dans streamlit_app/pages/, donc on remonte de 2 niveaux pour atteindre la racine du projet
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(PROJECT_ROOT)

import artefacts_pneumonia as art
import avertissement
import train_pneumonia_pytorch as trainer

st.set_page_config(page_title="Modèle & Performances", page_icon="📊", layout="wide")

# --- CONFIG ---
MODELS_DIR = os.path.join(PROJECT_ROOT, 'modèles')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'pneumonia_results')

def get_available_models():
    """Liste les fichiers .pth dans le dossier modèles."""
    if not os.path.exists(MODELS_DIR):
        return []
    files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pth')]
    # Tri par date (le nom commence par YYYY_MM_DD)
    files.sort(reverse=True)
    return files

# --- SIDEBAR CONTROLS ---
st.sidebar.subheader("🛠️ Gestion du Modèle")

# Section Entraînement
if st.sidebar.button("🚀 Entraîner un nouveau modèle"):
    with st.spinner("Entraînement en cours... Cela peut prendre du temps (voir console pour détails)."):
        try:
            # Pour que le script d'entraînement marche, on doit être sûr du Working Directory
            # Cependant, trainer.main() utilise des chemins relatifs. 
            # On change temporairement le CWD vers la racine du projet
            original_cwd = os.getcwd()
            os.chdir(PROJECT_ROOT)
            
            trainer.main()
            
            os.chdir(original_cwd) # Retour au dossier original
            
            st.sidebar.success("Entraînement terminé avec succès !")
            time.sleep(1)
            st.rerun() 
        except Exception as e:
            st.sidebar.error(f"Erreur d'entraînement : {e}")

# Section Sélection Modèle
available_models = get_available_models()
selected_model_name = st.sidebar.selectbox(
    "Choisir un modèle pour voir ses résultats :", 
    available_models,
    index=0 if available_models else None
)

# Extraction de la date du modèle pour trouver le dossier résultats
current_results_path = None
date_prefix = "N/A"

if selected_model_name:
    try:
        # On suppose que les 10 premiers caractères sont la date YYYY_MM_DD
        date_prefix = selected_model_name[:10] 
        current_results_path = os.path.join(RESULTS_DIR, date_prefix)
    except:
        st.sidebar.warning("Format de nom de modèle non reconnu.")


# --- MAIN CONTENT ---
st.title("📊 Tableau de Bord du Modèle")
avertissement.afficher()

if not current_results_path or not os.path.exists(current_results_path):
    st.info("👋 Bienvenue ! Sélectionnez un modèle dans la barre latérale pour voir ses performances détaillées.")
    st.warning(f"Aucun dossier de résultats trouvé pour ce modèle : {current_results_path}")
else:
    st.success(f"Affichage des résultats pour le modèle du : **{date_prefix}**")
    
    # --- LAYOUT ---
    
    # Ligne 1 : Historique et ROC
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Historique d'Entraînement")
        hist_img = os.path.join(current_results_path, "training_history.png")
        if os.path.exists(hist_img):
            st.image(hist_img, caption="Loss & Accuracy durant les Phases 1 & 2")
            st.markdown("""
            **Explication :**
            * **Loss :** Doit descendre. Indique l'erreur du modèle.
            * **Accuracy :** Doit monter.
            """)
        else:
            st.warning("Graphique d'historique manquant.")

    with col2:
        st.subheader("🔄 Courbe ROC & AUC")
        roc_img = os.path.join(current_results_path, "roc_curve.png")
        if os.path.exists(roc_img):
            st.image(roc_img, caption="Performance de discrimination")
            st.markdown("""
            **Explication :**
            L'AUC (Area Under Curve) mesure la capacité du modèle à séparer les classes. 
            Plus l'aire est proche de 1, plus le modèle est performant.
            """)
        else:
            st.warning("Courbe ROC manquante.")

    st.markdown("---")

    # Ligne 2 : Matrice et Rapport d'Évaluation
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🟦 Matrice de Confusion")
        cm_img = os.path.join(current_results_path, "confusion_matrix.png")
        if os.path.exists(cm_img):
            st.image(cm_img, caption="Répartition des prédictions")
            st.markdown("""
            **Lecture :**
            * **Diagonale :** Bonnes prédictions.
            * **Bas-Gauche (Faux Négatifs) :** Malades manqués (**À minimiser !**).
            """)
        else:
            st.warning("Matrice de confusion manquante.")

    with col4:
        st.subheader("📋 Rapport d'Évaluation")
        # Le nom du fichier est simplement evaluation_report.txt selon l'utilisateur
        report_file = os.path.join(current_results_path, "evaluation_report.txt")
        
        # Fallback au cas où le préfixe de date est présent
        if not os.path.exists(report_file):
            report_file = os.path.join(current_results_path, f"{date_prefix}_evaluation_report.txt")

        if os.path.exists(report_file):
            with open(report_file, "r") as f:
                report_content = f.read()
            st.text_area("Métriques détaillées", report_content, height=400)
        else:
            st.warning(f"Fichier de rapport introuvable : {report_file}")
