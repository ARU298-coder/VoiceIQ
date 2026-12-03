
from pathlib import Path
import importlib
import sys
import pandas as pd

BASE = Path(__file__).resolve().parent

passed = 0
failed = 0
warnings = 0

def check(name, condition, details=""):
    global passed, failed

    if condition:
        print(f"PASS: {name}")
        passed += 1
    else:
        print(f"FAIL: {name} {details}")
        failed += 1

print("\n========== VOICEIQ PROJECT CHECK ==========\n")

# 1. Python environment
print("Python:", sys.version.split()[0])
print("Interpreter:", sys.executable)

check(
    "Virtual environment",
    sys.prefix != sys.base_prefix
)

# 2. Required libraries
libraries = [
    "pandas", "numpy", "nltk", "spacy",
    "sklearn", "matplotlib", "wordcloud",
    "textblob", "requests"
]

print("\n--- LIBRARY CHECK ---")

for lib in libraries:
    try:
        importlib.import_module(lib)
        check(lib, True)
    except Exception as e:
        check(lib, False, str(e))

# 3. spaCy model
print("\n--- SPACY MODEL ---")

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    check("spaCy English model", True)
except Exception as e:
    check("spaCy English model", False, str(e))

# 4. Project files
print("\n--- PROJECT FILES ---")

files = [
    "src/fetch_data.py",
    "src/preprocessing.py",
    "src/text_analysis.py",
    "src/ner_pos.py",
    "src/sentiment.py",
    "data/processed/reviews.csv",
    "data/processed/cleaned_reviews.csv",
    "outputs/wordcloud.png",
    "outputs/word_frequency.png",
    "outputs/bigrams.csv",
    "outputs/trigrams.csv",
    "outputs/linguistic_analysis.csv",
    "outputs/sentiment_results.csv",
    "outputs/sentiment_distribution.png",
    "outputs/subjectivity_distribution.png"
]

for file in files:
    path = BASE / file
    check(file, path.is_file())

# 5. Dataset validation
print("\n--- DATASET VALIDATION ---")

dataset_path = BASE / "data/processed/cleaned_reviews.csv"

if dataset_path.exists():
    try:
        df = pd.read_csv(dataset_path)

        print("Dataset rows:", len(df))
        print("Columns:", df.columns.tolist())

        check("Dataset is not empty", len(df) > 0)

        check(
            "Original review column",
            "review_text" in df.columns
        )

        check(
            "Cleaned text column",
            "cleaned_text" in df.columns
        )

        if "cleaned_text" in df.columns:
            nonempty = (
                df["cleaned_text"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
                .sum()
            )

            check(
                "Preprocessed text available",
                nonempty > 0
            )

    except Exception as e:
        check("Dataset readable", False, str(e))

# 6. Sentiment output validation
print("\n--- SENTIMENT VALIDATION ---")

sentiment_path = BASE / "outputs/sentiment_results.csv"

if sentiment_path.exists():
    try:
        sentiment_df = pd.read_csv(sentiment_path)

        required = [
            "review_text",
            "polarity",
            "subjectivity",
            "sentiment"
        ]

        check(
            "Sentiment columns",
            all(c in sentiment_df.columns for c in required)
        )

        if all(c in sentiment_df.columns for c in required):
            check(
                "Polarity range",
                sentiment_df["polarity"]
                .dropna().between(-1, 1).all()
            )

            check(
                "Subjectivity range",
                sentiment_df["subjectivity"]
                .dropna().between(0, 1).all()
            )

            check(
                "Valid sentiment labels",
                sentiment_df["sentiment"]
                .dropna()
                .isin(["Positive", "Negative", "Neutral"])
                .all()
            )

            check(
                "Sentiment row count",
                len(sentiment_df) > 0
            )

    except Exception as e:
        check("Sentiment output readable", False, str(e))

# 7. Functional NLP test
print("\n--- FUNCTIONAL NLP TEST ---")

try:
    from textblob import TextBlob

    positive = TextBlob("This product is amazing!").sentiment.polarity
    negative = TextBlob("This product is terrible!").sentiment.polarity

    check(
        "Sentiment distinguishes positive and negative",
        positive > negative
    )

except Exception as e:
    check("Functional sentiment test", False, str(e))

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")

    doc = nlp("Amazon delivered a laptop on Monday.")

    check(
        "POS tagging works",
        any(token.pos_ == "VERB" for token in doc)
    )

    check(
        "NER produces entities",
        len(doc.ents) > 0
    )

    check(
        "Noun chunking works",
        len(list(doc.noun_chunks)) > 0
    )

except Exception as e:
    check("Functional spaCy test", False, str(e))

# Final result
print("\n========== FINAL REPORT ==========")
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nSUCCESS: Basic project checks passed!")
else:
    print("\nSome checks failed. Review the failures above.")

print("\nNote: These checks verify basic setup and")
print("outputs, not model accuracy or NLP quality.")
