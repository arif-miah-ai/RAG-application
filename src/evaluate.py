import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "sms.csv"
)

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
# 2. Load Dataset
# ==========================================

df = pd.read_csv(DATA_PATH)

df = df[["label", "message"]].copy()

df = df.dropna(
    subset=["label", "message"]
)

df = df.drop_duplicates(
    subset=["message"]
).reset_index(drop=True)


# ==========================================
# 3. Features and Target
# ==========================================

X = df["message"]
y = df["label"]


# ==========================================
# 4. Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. Load Saved Objects
# ==========================================

vectorizer = joblib.load(
    VECTORIZER_PATH
)

model = joblib.load(
    MODEL_PATH
)


# ==========================================
# 6. Transform Test Data
# ==========================================

X_test_tfidf = vectorizer.transform(X_test)


# ==========================================
# 7. Prediction
# ==========================================

y_pred = model.predict(
    X_test_tfidf
)


# ==========================================
# 8. Evaluation Metrics
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam"
)


print("\n========== MODEL EVALUATION ==========\n")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


# ==========================================
# 9. Classification Report
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ==========================================
# 10. Confusion Matrix
# ==========================================

print("\n========== CONFUSION MATRIX ==========\n")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)