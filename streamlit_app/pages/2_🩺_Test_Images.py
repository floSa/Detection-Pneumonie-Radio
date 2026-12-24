import streamlit as st
import os
import sys
import time
import torch
from torchvision import transforms
from PIL import Image

# --- SETUP PATHS ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(PROJECT_ROOT)

import artefacts_pneumonia as art
import avertissement

st.set_page_config(page_title="Test Images", page_icon="🩺", layout="wide")

# --- CONFIG ---
MODELS_DIR = os.path.join(PROJECT_ROOT, 'modèles')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CSS STYLES ---
st.markdown("""
<style>
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 20px;
        font-family: sans-serif;
    }
    .normal-case {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .pneumonia-case {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
</style>
""", unsafe_allow_html=True)


# --- UTILS ---
def get_available_models():
    if not os.path.exists(MODELS_DIR):
        return []
    files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.pth')]
    files.sort(reverse=True)
    return files

def load_model(model_path):
    """Charge le modèle sélectionné (gère state_dict ou modèle complet)."""
    try:
        # Chargement des données
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        
        # Cas 1 : C'est un dictionnaire de poids (state_dict)
        if isinstance(checkpoint, dict):
            model = art.create_model(DEVICE, pretrained=False)
            model.load_state_dict(checkpoint)
        # Cas 2 : C'est l'objet modèle complet
        else:
            model = checkpoint
            model = model.to(DEVICE)
            
        model.eval()
        return model
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : {e}")
        return None

def predict_image(model, image, reglages):
    """Prétraite comme à l'entraînement, puis prédit."""
    transform = transforms.Compose([
        transforms.Resize((reglages["img_size"], reglages["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(reglages["mean"], reglages["std"])
    ])
    
    # Adaptation RGB si besoin
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(img_tensor)
        proba = torch.sigmoid(output).item()
        
    return proba


# --- MAIN CONTENT ---
st.title("🩺 Essai du modèle")
avertissement.afficher()
st.markdown("Chargez une radiographie thoracique du jeu de test pour voir la réponse du modèle.")

# Sélecteur de modèle (répliqué ici pour être autonome sur la page)
available_models = get_available_models()
selected_model_name = st.selectbox(
    "Modèle utilisé pour l'analyse :", 
    available_models,
    index=0 if available_models else None
)

if not selected_model_name:
    st.error("⚠️ Aucun modèle disponible. Veuillez en entraîner un dans la section 'Modèle & Performances'.")
else:
    # Upload
    uploaded_file = st.file_uploader("Choisissez une image X-Ray (JPEG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col_img, col_res = st.columns([1, 1])
        
        # Affichage image
        image = Image.open(uploaded_file)
        with col_img:
            st.image(image, caption="Image chargée", width="stretch")

        # Bouton Analyser
        with col_res:
            st.markdown("### Résultats de l'analyse")
            
            if st.button("🔍 Analyser l'image", type="primary"):
                # Chargement du modèle juste avant l'inférence
                model_path = os.path.join(MODELS_DIR, selected_model_name)
                model = load_model(model_path)
                
                if model:
                    with st.spinner("Calcul du modèle..."):
                        # Prédiction
                        probability = predict_image(model, image, art.charger_reglages(model_path))
                        
                        # Logique de seuil
                        is_pneumonia = probability > 0.5
                        score = probability if is_pneumonia else 1 - probability
                        
                        time.sleep(0.5) # Petit effet d'attente UX

                        if is_pneumonia:
                            st.markdown(f"""
                            <div class="prediction-card pneumonia-case">
                                <h2>Réponse du modèle : PNEUMONIA</h2>
                                <h1>{score:.1%}</h1>
                                <p>Score du modèle, non calibré</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.warning("Ce n'est pas un diagnostic : le modèle se trompe et n'explique pas sa réponse.")
                        else:
                            st.markdown(f"""
                            <div class="prediction-card normal-case">
                                <h2>Réponse du modèle : NORMAL</h2>
                                <h1>{score:.1%}</h1>
                                <p>Score du modèle, non calibré</p>
                            </div>
                            """, unsafe_allow_html=True)
                            st.info("Cela n'écarte ni une pneumonie ni une autre maladie.")
                        
                        st.markdown("---")
                        st.caption(f"Score brut (Probabilité Pneumonie) : {probability:.4f}")
