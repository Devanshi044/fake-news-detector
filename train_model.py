import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
# Download from Kaggle: https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset
# Place Fake.csv and True.csv in the dataset/ folder

DATASET_PATH = "dataset/"

print("📂 Loading dataset...")

fake_df = pd.read_csv(os.path.join(DATASET_PATH, "Fake.csv"))
true_df = pd.read_csv(os.path.join(DATASET_PATH, "True.csv"))

fake_df["label"] = 0   # 0 = Fake
true_df["label"] = 1   # 1 = Real

df = pd.concat([fake_df, true_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"✅ Dataset loaded: {len(df)} articles")
print(f"   Fake: {len(fake_df)} | Real: {len(true_df)}")

# ─────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────
# Combine title + text for better features
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["content"] = df["content"].str.lower()

X = df["content"]
y = df["label"]

# ─────────────────────────────────────────────
# 3. Train/Test Split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n🔀 Train size: {len(X_train)} | Test size: {len(X_test)}")

# ─────────────────────────────────────────────
# 4. TF-IDF Vectorization
# ─────────────────────────────────────────────
print("\n🔢 Vectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2)   # unigrams + bigrams
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# ─────────────────────────────────────────────
# 5. Train Model
# ─────────────────────────────────────────────
print("🤖 Training PassiveAggressiveClassifier...")
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train_tfidf, y_train)

# ─────────────────────────────────────────────
# 6. Evaluate
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)

print(f"\n📊 Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# ─────────────────────────────────────────────
# 7. Save Model + Vectorizer
# ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Save accuracy for display in app
with open("model/accuracy.txt", "w") as f:
    f.write(f"{acc * 100:.2f}")

print("\n✅ Model saved to model/model.pkl")
print("✅ Vectorizer saved to model/vectorizer.pkl")
print("\n🚀 Run `python app.py` to start the web app!")
