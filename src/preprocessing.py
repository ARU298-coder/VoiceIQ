
import re
from pathlib import Path

import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output paths
INPUT_FILE = BASE_DIR / "data/processed/reviews.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/cleaned_reviews.csv"

# NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    # 1. Convert to lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 3. Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # 4. Word tokenization
    tokens = word_tokenize(text)

    # 5. Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # 6. Lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


def main():
    # Load reviews
    df = pd.read_csv(INPUT_FILE)

    print("Dataset loaded!")
    print("Total reviews:", len(df))
    print("Columns:", df.columns.tolist())

    # Identify review text column
    possible_columns = [
        "review_body",
        "review",
        "text",
        "complaint_text"
    ]

    text_column = next(
        (col for col in possible_columns if col in df.columns),
        None
    )

    if text_column is None:
        raise ValueError(
            "Review text column not found!"
        )

    # Remove empty and duplicate reviews
    df = df.dropna(subset=[text_column]).copy()
    df = df.drop_duplicates(subset=[text_column])

    # Standardize column name
    df = df.rename(
        columns={text_column: "review_text"}
    )

    print("\nStarting NLP preprocessing...")

    df["cleaned_text"] = df["review_text"].apply(
        preprocess_text
    )

    # Save processed data
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing completed!")
    print("Processed reviews:", len(df))
    print("Saved to:", OUTPUT_FILE)

    # Display example
    print("\nOriginal review:")
    print(df["review_text"].iloc[0])

    print("\nCleaned review:")
    print(df["cleaned_text"].iloc[0])


if __name__ == "__main__":
    main()
