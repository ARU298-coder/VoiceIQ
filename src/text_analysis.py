
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.util import ngrams

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/cleaned_reviews.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed reviews
df = pd.read_csv(INPUT_FILE)

if "cleaned_text" not in df.columns:
    raise ValueError("cleaned_text column not found!")

# Convert all reviews into a list of tokens
reviews = df["cleaned_text"].fillna("").astype(str)

tokens = []

for review in reviews:
    tokens.extend(review.split())

if not tokens:
    raise ValueError("No words found in the dataset!")

print("Total reviews:", len(df))
print("Total words:", len(tokens))

# ---------------------------------------
# 1. WORD FREQUENCY ANALYSIS
# ---------------------------------------

word_counts = Counter(tokens)

top_10 = word_counts.most_common(10)

print("\nTOP 10 FREQUENT WORDS")

for word, count in top_10:
    print(word, ":", count)

# Save word frequencies
frequency_df = pd.DataFrame(
    top_10,
    columns=["word", "frequency"]
)

frequency_df.to_csv(
    OUTPUT_DIR / "top_10_words.csv",
    index=False
)

# ---------------------------------------
# 2. WORD FREQUENCY BAR CHART
# ---------------------------------------

words = [word for word, count in top_10]
counts = [count for word, count in top_10]

plt.figure(figsize=(10, 5))

plt.bar(words, counts)

plt.title("Top 10 Frequent Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "word_frequency.png",
    dpi=150
)

plt.close()

print("\nWord frequency graph saved!")

# ---------------------------------------
# 3. WORD CLOUD
# ---------------------------------------

wordcloud = WordCloud(
    width=900,
    height=450,
    background_color="white",
    max_words=100
).generate_from_frequencies(word_counts)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Customer Review Word Cloud")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "wordcloud.png",
    dpi=150
)

plt.close()

print("Word cloud saved!")

# ---------------------------------------
# 4. BIGRAM AND TRIGRAM ANALYSIS
# ---------------------------------------

# Generate n-grams within each review,
# not across unrelated review boundaries.

bigram_counts = Counter()
trigram_counts = Counter()

for review in reviews:
    words_in_review = review.split()

    bigram_counts.update(
        ngrams(words_in_review, 2)
    )

    trigram_counts.update(
        ngrams(words_in_review, 3)
    )

print("\nTOP 10 BIGRAMS")

for phrase, count in bigram_counts.most_common(10):
    print(" ".join(phrase), ":", count)

print("\nTOP 10 TRIGRAMS")

for phrase, count in trigram_counts.most_common(10):
    print(" ".join(phrase), ":", count)

# Save n-gram results
pd.DataFrame(
    [
        (" ".join(phrase), count)
        for phrase, count in bigram_counts.most_common(10)
    ],
    columns=["bigram", "frequency"]
).to_csv(OUTPUT_DIR / "bigrams.csv", index=False)

pd.DataFrame(
    [
        (" ".join(phrase), count)
        for phrase, count in trigram_counts.most_common(10)
    ],
    columns=["trigram", "frequency"]
).to_csv(OUTPUT_DIR / "trigrams.csv", index=False)

# ---------------------------------------
# 5. LAPLACE SMOOTHING
# ---------------------------------------

# Example: P(next_word | previous_word)
# with add-one smoothing.

vocabulary = set(tokens)
vocab_size = len(vocabulary) + 1  # Unknown token

def bigram_probability(previous_word, next_word):
    pair_count = bigram_counts[
        (previous_word, next_word)
    ]

    previous_count = sum(
        count
        for (first, second), count in bigram_counts.items()
        if first == previous_word
    )

    probability = (
        (pair_count + 1) /
        (previous_count + vocab_size)
    )

    return probability

print("\nLAPLACE SMOOTHING EXAMPLE")

example = bigram_counts.most_common(1)[0][0]

probability = bigram_probability(
    example[0],
    example[1]
)

print("Bigram:", " ".join(example))
print("Smoothed probability:", round(probability, 6))

print("\nText mining completed successfully!")
print("Results saved inside outputs/")
