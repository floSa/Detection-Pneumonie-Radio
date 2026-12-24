"""Avertissement affiché sur chaque page de l'application."""
import streamlit as st

TEXTE = (
    "**Ce n'est pas un outil médical.** Exercice d'apprentissage sur des radios d'enfants "
    "de 1 à 5 ans d'un seul hôpital. Ne l'utilisez pour aucune décision de santé : "
    "consultez un médecin."
)


def afficher():
    st.warning(TEXTE)
