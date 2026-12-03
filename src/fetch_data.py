
import requests
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT = BASE_DIR / "data/processed/reviews.csv"

URL = "https://datasets-server.huggingface.co/rows"

DATASET = "SetFit/amazon_reviews_multi_en"

# Fetch samples from different parts of the dataset
offsets = [0, 20000, 40000, 60000, 80000]

reviews = []

for offset in offsets:
    params = {
        "dataset": DATASET,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": 100
    }

    response = requests.get(
        URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    rows = response.json()["rows"]

    for item in rows:
        reviews.append(item["row"])

    print(f"Fetched {len(reviews)} reviews")

df = pd.DataFrame(reviews)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nLabel distribution:")
print(df["label_text"].value_counts())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nDataset saved:", OUTPUT)
print("Total reviews:", len(df))
