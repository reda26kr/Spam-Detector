# ==========================================================
# app.py
# Interface Streamlit pour le projet Spam Detector
# ==========================================================


# ==========================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ==========================================================

# Streamlit permet de créer une interface web simple en Python
import streamlit as st

# joblib permet de charger le modèle et le vectorizer sauvegardés
import joblib

# re permet d'utiliser les expressions régulières pour nettoyer le texte
import re

# string contient les signes de ponctuation
import string

# pandas permet de créer un tableau pour afficher les probabilités
import pandas as pd

# matplotlib permet de créer un graphique simple
import matplotlib.pyplot as plt


# ==========================================================
# 2. CHARGEMENT DU MODÈLE ET DU VECTORIZER
# ==========================================================

# On charge le modèle sauvegardé depuis le notebook
model = joblib.load("spam_model.pkl")

# On charge le vectorizer TF-IDF sauvegardé depuis le notebook
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ==========================================================
# 3. FONCTION DE NETTOYAGE DU TEXTE
# ==========================================================

def clean_text(text):
    """
    Cette fonction nettoie le message saisi par l'utilisateur.
    Elle doit être identique à celle utilisée dans le notebook.
    """

    # Convertir le texte en minuscules
    text = text.lower()

    # Supprimer les liens web
    text = re.sub(r"http\S+|www\S+", "", text)

    # Supprimer les chiffres
    text = re.sub(r"\d+", "", text)

    # Supprimer la ponctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Supprimer les espaces inutiles au début et à la fin
    text = text.strip()

    # Retourner le texte nettoyé
    return text


# ==========================================================
# 4. CONFIGURATION DE LA PAGE STREAMLIT
# ==========================================================

# Configuration générale de la page web
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered"
)


# ==========================================================
# 5. TITRE ET DESCRIPTION
# ==========================================================

# Titre principal de l'application
st.title("📩 Spam Detector - Email / SMS")

# Petite description du projet
st.write(
    """
    Cette application utilise un modèle de Machine Learning pour détecter
    si un message est **SPAM** ou **NOT SPAM**.
    """
)

# Séparateur visuel
st.markdown("---")


# ==========================================================
# 6. ZONE DE SAISIE DU MESSAGE
# ==========================================================

# Zone dans laquelle l'utilisateur peut taper son message
user_message = st.text_area(
    "Tape ton message ici :",
    height=150,
    placeholder="Exemple : Congratulations! You won a free iPhone..."
)


# ==========================================================
# 7. BOUTON DE PRÉDICTION
# ==========================================================

# Lorsque l'utilisateur clique sur ce bouton, l'analyse commence
if st.button("Analyser le message"):

    # Vérifier que l'utilisateur a bien écrit un message
    if user_message.strip() == "":
        st.warning("Veuillez entrer un message avant de lancer l'analyse.")

    else:
        # Nettoyer le message avec la même fonction que dans le notebook
        cleaned_message = clean_text(user_message)

        # Transformer le message nettoyé en vecteur TF-IDF
        message_vector = vectorizer.transform([cleaned_message])

        # Prédire la classe du message
        prediction = model.predict(message_vector)[0]

        # Calculer les probabilités des deux classes
        probabilities = model.predict_proba(message_vector)[0]

        # Récupérer les probabilités séparément
        not_spam_probability = probabilities[0]
        spam_probability = probabilities[1]

        # ==================================================
        # 8. AFFICHAGE DU RÉSULTAT
        # ==================================================

        st.subheader("Résultat de la prédiction")

        # Si la prédiction vaut 1, le message est spam
        if prediction == 1:
            st.error("🚨 Résultat : SPAM")
        else:
            st.success("✅ Résultat : NOT SPAM")

        # ==================================================
        # 9. AFFICHAGE DES PROBABILITÉS
        # ==================================================

        st.subheader("Probabilités du modèle")

        # Créer un petit tableau avec les probabilités
        prob_df = pd.DataFrame({
            "Classe": ["NOT SPAM", "SPAM"],
            "Probabilité": [
                round(not_spam_probability, 4),
                round(spam_probability, 4)
            ]
        })

        # Afficher le tableau
        st.dataframe(prob_df, use_container_width=True)

        # Créer un graphique en barres
        fig, ax = plt.subplots(figsize=(5, 3))

        ax.bar(
            prob_df["Classe"],
            prob_df["Probabilité"]
        )

        ax.set_ylim(0, 1)
        ax.set_ylabel("Probabilité")
        ax.set_title("Probabilité de prédiction")

        # Afficher le graphique dans Streamlit
        st.pyplot(fig)

        # ==================================================
        # 10. AFFICHAGE DU MESSAGE NETTOYÉ
        # ==================================================

        st.subheader("Message après nettoyage")

        st.info(cleaned_message)


# ==========================================================
# 11. SECTION EXPLICATIVE
# ==========================================================

st.markdown("---")

st.subheader("Comment fonctionne cette application ?")

st.write(
    """
    Le fonctionnement suit les étapes suivantes :

    1. L'utilisateur saisit un message.
    2. Le message est nettoyé : minuscules, suppression des liens, chiffres et ponctuation.
    3. Le texte est transformé en vecteur numérique avec TF-IDF.
    4. Le modèle Logistic Regression prédit la classe du message.
    5. L'application affiche le résultat et les probabilités.
    """
)

st.subheader("Modèle utilisé")

st.write(
    """
    Le modèle utilisé est une **Logistic Regression** entraînée sur le dataset
    SMS Spam Collection.

    Ce modèle a été choisi car il a obtenu de meilleurs résultats que
    Naive Bayes dans notre analyse, notamment pour la détection des messages spam.
    """
)