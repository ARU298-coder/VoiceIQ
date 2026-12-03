
import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer


def summarize_text(text, max_sentences=2):
    """
    Extractive summarization using TF-IDF.
    Selects the most informative sentences.
    """

    if not isinstance(text, str) or not text.strip():
        return "No text provided."

    # Split text into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    # Convert sentences into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return " ".join(sentences[:max_sentences])

    # Score sentences by TF-IDF weights
    scores = np.asarray(
        matrix.sum(axis=1)
    ).ravel()

    # Choose top-ranked sentences
    top_indices = np.argsort(scores)[-max_sentences:]

    # Preserve original sentence order
    top_indices = sorted(top_indices)

    summary = " ".join(
        sentences[i] for i in top_indices
    )

    return summary


if __name__ == "__main__":
    complaint = (
        "I ordered a laptop last week. "
        "The delivery was delayed by five days. "
        "When the laptop arrived, its screen was damaged. "
        "I contacted customer support several times "
        "but received no response. "
        "I want a replacement or refund."
    )

    print("\nORIGINAL COMPLAINT:")
    print(complaint)

    print("\nGENERATED SUMMARY:")
    print(summarize_text(complaint))

    print("\nSummarization completed successfully!")
