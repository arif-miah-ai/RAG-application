import streamlit as st
import joblib

from pathlib import Path


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "spam_classifier.pkl"
)

VECTORIZER_PATH = (
    BASE_DIR
    / "models"
    / "tfidf_vectorizer.pkl"
)


# ==========================================
# 2. Load Model
# ==========================================

model = joblib.load(
    MODEL_PATH
)

vectorizer = joblib.load(
    VECTORIZER_PATH
)


# ==========================================
# 3. Page Configuration
# ==========================================

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📱"
)


# ==========================================
# 4. Title
# ==========================================

st.title("📱 SMS Spam Classifier")

st.write(
    "Enter an SMS message and the model "
    "will classify it as Spam or Ham."
)


# ==========================================
# 5. User Input
# ==========================================

message = st.text_area(
    "Enter your SMS:",
    height=150
)


# ==========================================
# 6. Prediction
# ==========================================

if st.button("Predict"):

    if message.strip() == "":
        st.warning(
            "Please enter an SMS message."
        )

    else:

        message_tfidf = vectorizer.transform(
            [message]
        )

        prediction = model.predict(
            message_tfidf
        )[0]

        probability = model.predict_proba(
            message_tfidf
        ).max()


        # ==================================
        # Result
        # ==================================

        if prediction == "spam":

            st.error("🚨 SPAM")

        else:

            st.success("✅ HAM")


        st.write(
            f"Confidence: {probability:.2%}"
        )