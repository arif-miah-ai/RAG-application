import joblib

from pathlib import Path


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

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
# 3. Prediction Function
# ==========================================

def predict_sms(message):

    message_tfidf = vectorizer.transform(
        [message]
    )

    prediction = model.predict(
        message_tfidf
    )[0]

    probability = model.predict_proba(
        message_tfidf
    ).max()

    return prediction, probability


# ==========================================
# 4. Test Prediction
# ==========================================

if __name__ == "__main__":

    message = input(
        "\nEnter SMS message: "
    )

    prediction, probability = predict_sms(
        message
    )

    print("\n========== PREDICTION ==========\n")

    print("Message:", message)

    print("Prediction:", prediction)

    print(
        f"Confidence: {probability:.2%}"
    )