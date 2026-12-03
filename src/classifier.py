
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE = Path(__file__).resolve().parent.parent

DATA = BASE / "data/processed/cleaned_reviews.csv"
MODEL = BASE / "models/review_classifier.joblib"

MODEL.parent.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA)

df = df.dropna(subset=["cleaned_text", "label"])

X = df["cleaned_text"].astype(str)
y = df["label"].astype(int)

print("Total reviews:", len(df))
print("\nLabels:")
print(y.value_counts().sort_index())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build NLP + ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

print("\nTraining model...")
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

print("\nMODEL ACCURACY:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, MODEL)

print("\nModel saved:", MODEL)
print("Training completed successfully!")
