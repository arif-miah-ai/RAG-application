import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "sms.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = MODEL_DIR / "spam_classifier.pkl"


# ==========================================
# 2. Load Dataset
# ==========================================

print("\n========== LOADING DATASET ==========\n")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# ==========================================
# 3. Select Required Columns
# ==========================================

df = df[["label", "message"]].copy()

df = df.dropna(
    subset=["label", "message"]
)

df = df.drop_duplicates(
    subset=["message"]
).reset_index(drop=True)


print("Clean dataset shape:", df.shape)


# ==========================================
# 4. Features and Target
# ==========================================

X = df["message"]
y = df["label"]


# ==========================================
# 5. Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n========== TRAIN TEST SPLIT ==========\n")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 6. TF-IDF Vectorization
# ==========================================

print("\n========== TF-IDF ==========\n")

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


print("Training TF-IDF shape:",
      X_train_tfidf.shape)

print("Testing TF-IDF shape:",
      X_test_tfidf.shape)


# ==========================================
# 7. Train Model
# ==========================================

print("\n========== MODEL TRAINING ==========\n")

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_tfidf,
    y_train
)

print("Model training completed.")


# ==========================================
# 8. Save TF-IDF Vectorizer
# ==========================================

joblib.dump(
    vectorizer,
    VECTORIZER_PATH
)

print("\nTF-IDF vectorizer saved:")
print(VECTORIZER_PATH)


# ==========================================
# 9. Save Model
# ==========================================

joblib.dump(
    model,
    MODEL_PATH
)

print("\nModel saved:")
print(MODEL_PATH)


print("\n========== TRAINING COMPLETE ==========\n")