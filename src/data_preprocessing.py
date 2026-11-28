import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "sms.csv"


# ==========================================
# 2. Load Dataset
# ==========================================

print("\n========== LOADING DATASET ==========\n")

print("Dataset path:")
print(DATA_PATH)

df = pd.read_csv(DATA_PATH)


# ==========================================
# 3. Basic Dataset Information
# ==========================================

print("\n========== DATASET INFO ==========\n")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ==========================================
# 4. Missing Values
# ==========================================

print("\n========== MISSING VALUES ==========\n")

print(df.isnull().sum())


# ==========================================
# 5. Duplicate Rows
# ==========================================

print("\n========== DUPLICATES ==========\n")

print("Duplicate rows:", df.duplicated().sum())


# ==========================================
# 6. Class Distribution
# ==========================================

print("\n========== CLASS DISTRIBUTION ==========\n")

print(df["label"].value_counts())

print("\nClass percentage:")
print(df["label"].value_counts(normalize=True) * 100)


# ==========================================
# 7. Text Statistics
# ==========================================

df["text_length"] = df["message"].str.len()
df["word_count"] = df["message"].str.split().str.len()

print("\n========== TEXT STATISTICS ==========\n")

print("Average text length:",
      df["text_length"].mean())

print("Average word count:",
      df["word_count"].mean())


# ==========================================
# 8. Select Required Columns
# ==========================================

df = df[["label", "message"]].copy()

print("\n========== AFTER SELECTING COLUMNS ==========\n")

print("Dataset shape:", df.shape)


# ==========================================
# 9. Missing Value Cleaning
# ==========================================

df = df.dropna(subset=["label", "message"])

print("\n========== AFTER MISSING VALUE CLEANING ==========\n")

print("Dataset shape:", df.shape)


# ==========================================
# 10. Duplicate Cleaning
# ==========================================

print("\n========== BEFORE DUPLICATE REMOVAL ==========\n")

print("Rows:", len(df))

print("Unique messages:",
      df["message"].nunique())

print("Duplicate messages:",
      df["message"].duplicated().sum())


df = df.drop_duplicates(
    subset=["message"]
).reset_index(drop=True)


print("\n========== AFTER DUPLICATE REMOVAL ==========\n")

print("Dataset shape:", df.shape)


# ==========================================
# 11. Features and Target
# ==========================================

X = df["message"]
y = df["label"]


# ==========================================
# 12. Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 13. Train/Test Information
# ==========================================

print("\n========== TRAIN TEST SPLIT ==========\n")

print("Total samples:", len(df))

print("Training samples:", len(X_train))

print("Testing samples:", len(X_test))


print("\nTraining class distribution:")
print(y_train.value_counts())


print("\nTesting class distribution:")
print(y_test.value_counts())


# ==========================================
# 14. Sample Training Data
# ==========================================

print("\n========== TRAINING SAMPLE ==========\n")

print(X_train.head())