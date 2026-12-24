import streamlit as st
import os
import sys

# Ajout du dossier parent au path pour importer les modules du projet
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import avertissement

# Configuration de la page (doit être la première commande Streamlit)
st.set_page_config(
    page_title="PneumoDetect AI - Accueil",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🫁 PneumoDetect AI")
    st.subheader("Classer des radios thoraciques par apprentissage profond : un exercice")
    avertissement.afficher()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Ce que fait le modèle
        
        Il range une radio thoracique dans une de deux cases, `NORMAL` ou `PNEUMONIA`. Il ne connaît
        aucune autre maladie, ne localise rien et répond même si l'image n'est pas une radio.
        
        ### Ce qu'il ne garantit pas
        
        Il manque des malades et donne des fausses alertes. Le seuil de décision (0,5) n'a pas été
        réglé, et le score affiché n'est pas calibré : ce n'est pas la probabilité d'être malade.
        """)
        
        st.info("""
        **Comment utiliser cette application ?**
        1. Allez dans **📊 Modèle & Performances** pour voir les statistiques d'entraînement.
        2. Allez dans **🩺 Test Images** pour essayer le modèle sur une radio.
        """)

    with col2:
        # On essaie d'afficher une image illustrative si disponible
        illustration_path = os.path.join("..", "pneumonia_results", "sample_images.png")
        if os.path.exists(illustration_path):
            st.image(illustration_path, caption="Exemples du Dataset Chest X-Ray")
        else:
            st.markdown("### 🧬 Technologie")
            st.markdown("""
            * **Architecture :** EfficientNet-B4
            * **Framework :** PyTorch
            * **Entraînement :** Transfer Learning + Fine-Tuning
            """)

    st.markdown("---")
    st.caption("Projet développé avec ❤️ en Python & Streamlit.")

if __name__ == "__main__":
    main()
