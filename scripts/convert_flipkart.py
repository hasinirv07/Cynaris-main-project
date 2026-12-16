"""Convert the Flipkart CSV to the project's required format.

Input columns:  Unnamed: 0, Product_name, Review, Rating
Output columns: review_id, product_name, category, review_text, rating, sentiment

Usage: python scripts/convert_flipkart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.utils import get_logger, project_path  # noqa: E402

logger = get_logger(__name__)


def rating_to_sentiment(rating: float) -> str:
    """Map star rating to sentiment label."""
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"


def main() -> int:
    input_path = project_path("data/raw/flipkart.csv")
    output_path = project_path("data/raw/flipkart_converted.csv")

    df = pd.read_csv(input_path)
    logger.info("Loaded %d rows from %s", len(df), input_path)

    # Drop rows with missing review or rating
    df = df.dropna(subset=["Review", "Rating"])
    df = df[df["Review"].astype(str).str.strip() != ""]

    # Build the converted dataframe
    converted = pd.DataFrame()
    converted["review_id"] = ["R" + str(i + 1) for i in range(len(df))]
    converted["product_name"] = df["Product_name"].astype(str).str.strip()
    converted["category"] = "flipkart"
    converted["review_text"] = df["Review"].astype(str).str.strip()
    converted["rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    converted = converted.dropna(subset=["rating"])
    converted["rating"] = converted["rating"].astype(int)
    converted["sentiment"] = converted["rating"].map(rating_to_sentiment)

    # Show class distribution
    print("Class distribution:")
    print(converted["sentiment"].value_counts())
    print(f"\nTotal rows: {len(converted)}")

    converted.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Saved converted file to %s", output_path)
    print(f"\nSaved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
