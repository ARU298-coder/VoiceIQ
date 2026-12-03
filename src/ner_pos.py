
from pathlib import Path
import json

import pandas as pd
import spacy

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/cleaned_reviews.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load small English spaCy model
nlp = spacy.load("en_core_web_sm")


def analyze_text(doc):
    # 1. Named Entity Recognition
    entities = [
        {
            "text": ent.text,
            "label": ent.label_
        }
        for ent in doc.ents
    ]

    # 2. POS Tagging
    pos_tags = [
        {
            "word": token.text,
            "pos": token.pos_,
            "tag": token.tag_
        }
        for token in doc
        if not token.is_space
    ]

    # 3. Noun Phrase Chunking
    chunks = [
        chunk.text
        for chunk in doc.noun_chunks
    ]

    # 4. Morphological Analysis
    morphology = [
        {
            "word": token.text,
            "lemma": token.lemma_,
            "morphology": str(token.morph)
        }
        for token in doc
        if token.is_alpha
    ]

    return entities, pos_tags, chunks, morphology


def main():
    # Read preprocessed dataset
    df = pd.read_csv(INPUT_FILE)

    if "review_text" not in df.columns:
        raise ValueError(
            "review_text column missing!"
        )

    # Use 100 reviews initially to save time
    df = df.head(100).copy()

    print("Loaded reviews:", len(df))
    print("Starting spaCy analysis...")

    # Use original review text, not cleaned text
    texts = df["review_text"].fillna("").astype(str)

    results = []

    for text, doc in zip(
        texts,
        nlp.pipe(texts, batch_size=32)
    ):
        entities, pos_tags, chunks, morphology = (
            analyze_text(doc)
        )

        results.append({
            "review_text": text,
            "entities": json.dumps(entities),
            "pos_tags": json.dumps(pos_tags),
            "noun_chunks": json.dumps(chunks),
            "morphology": json.dumps(morphology)
        })

    result_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "linguistic_analysis.csv"
    result_df.to_csv(output_file, index=False)

    print("\nAnalysis completed!")
    print("Saved to:", output_file)

    if not result_df.empty:
        first = result_df.iloc[0]

        print("\nOriginal review:")
        print(first["review_text"])

        print("\nNamed Entities:")
        print(first["entities"])

        print("\nPOS Tags:")
        print(first["pos_tags"])

        print("\nNoun Phrases:")
        print(first["noun_chunks"])

        print("\nMorphological Analysis:")
        print(first["morphology"])


if __name__ == "__main__":
    main()
