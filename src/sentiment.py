
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/cleaned_reviews.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------
# 1. SENTIMENT ANALYSIS
# ---------------------------------

def analyze_sentiment(text):
    if not isinstance(text, str):
        text = ""

    analysis = TextBlob(text)

    polarity = analysis.sentiment.polarity
    subjectivity = analysis.sentiment.subjectivity

    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return polarity, subjectivity, sentiment


# ---------------------------------
# 2. LOAD DATASET
# ---------------------------------

df = pd.read_csv(INPUT_FILE)

if "review_text" not in df.columns:
    raise ValueError("review_text column missing!")

print("Total reviews:", len(df))

# Always use original review text
results = df["review_text"].fillna("").apply(
    analyze_sentiment
)

df[
    ["polarity", "subjectivity", "sentiment"]
] = pd.DataFrame(
    results.tolist(),
    index=df.index
)

# ---------------------------------
# 3. SAVE RESULTS
# ---------------------------------

output_file = OUTPUT_DIR / "sentiment_results.csv"

df.to_csv(output_file, index=False)

print("\nSentiment analysis completed!")
print("Saved to:", output_file)


# ---------------------------------
# 4. SENTIMENT DISTRIBUTION
# ---------------------------------

counts = df["sentiment"].value_counts()

print("\nSentiment Distribution:")
print(counts)

plt.figure(figsize=(8, 5))

counts.plot(kind="bar")

plt.title("Customer Review Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sentiment_distribution.png",
    dpi=150
)

plt.close()


# ---------------------------------
# 5. SUBJECTIVITY ANALYSIS
# ---------------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    df["subjectivity"],
    bins=20
)

plt.title("Customer Review Subjectivity")
plt.xlabel("Subjectivity Score")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "subjectivity_distribution.png",
    dpi=150
)

plt.close()


# ---------------------------------
# 6. OPTIONAL MODEL EVALUATION
# ---------------------------------

# Some Amazon review datasets include star ratings.
# Map 1-2 stars to Negative, 3 to Neutral,
# and 4-5 to Positive as proxy labels.

rating_column = next(
    (
        col for col in ["stars", "star_rating", "rating"]
        if col in df.columns
    ),
    None
)

if rating_column is not None:
    ratings = pd.to_numeric(
        df[rating_column], errors="coerce"
    )

    valid = ratings.between(1, 5)

    if valid.any():
        def rating_to_sentiment(rating):
            if rating <= 2:
                return "Negative"
            elif rating == 3:
                return "Neutral"
            return "Positive"

        y_true = ratings[valid].apply(
            rating_to_sentiment
        )

        y_pred = df.loc[valid, "sentiment"]

        print("\nEvaluation against star ratings:")
        print(
            "Accuracy:",
            round(accuracy_score(y_true, y_pred), 4)
        )

        print(
            classification_report(
                y_true,
                y_pred,
                labels=["Negative", "Neutral", "Positive"],
                zero_division=0
            )
        )

        print(
            "Confusion Matrix:\n",
            confusion_matrix(
                y_true,
                y_pred,
                labels=["Negative", "Neutral", "Positive"]
            )
        )

print("\nSample Results:")

print(
    df[
        ["review_text", "polarity",
         "subjectivity", "sentiment"]
    ].head().to_string(index=False)
)

print("\nStep 7 completed successfully!")

