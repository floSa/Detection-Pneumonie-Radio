import streamlit as st
import os
import sys

# Ajout du dossier parent au path pour importer les modules du projet
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Configuration de la page (doit être la première commande Streamlit)
st.set_page_config(
    page_title="PneumoDetect AI - Accueil",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("🫁 PneumoDetect AI")
    st.subheader("Assistance au Diagnostic de Pneumonie par Deep Learning")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🏥 Contexte Médical & Objectifs
        
        La pneumonie est une infection respiratoire aiguë affectant les poumons. Elle reste une cause majeure de mortalité, en particulier chez les enfants et les personnes âgées, lorsqu'elle n'est pas détectée à temps.
        
        Ce projet utilise l'**Intelligence Artificielle (Deep Learning)** pour assister les radiologues dans la détection rapide d'opacités pulmonaires sur des radiographies thoraciques (Chest X-Ray).
        
        #### 🎯 Notre Mission : Zéro Faux Négatif
        En médecine, l'erreur la plus critique est de déclarer un patient "sain" alors qu'il est malade (**Faux Négatif**). Ce retard de diagnostic peut être fatal.
        
        Notre IA est donc optimisée pour maximiser le **Rappel (Recall)**, c'est-à-dire sa capacité à ne rater aucun cas positif, même au prix de quelques fausses alertes (qui seront rapidement écartées par le médecin).
        """)
        
        st.info("""
        **Comment utiliser cette application ?**
        1. Allez dans **📊 Modèle & Performances** pour voir les statistiques d'entraînement.
        2. Allez dans **🩺 Test Images** pour uploader une radio et obtenir un pré-diagnostic.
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
