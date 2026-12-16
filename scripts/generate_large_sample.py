"""Generate a larger synthetic dataset (600 rows) for pipeline demonstration.

This is clearly labelled synthetic data (source=synthetic on every row).
It is larger and more varied than the 90-row sample so DistilBERT can learn
basic sentiment patterns and produce a non-trivial confusion matrix.

Usage: python scripts/generate_large_sample.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.utils import get_logger, project_path  # noqa: E402

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Review templates per sentiment
# ---------------------------------------------------------------------------
POSITIVE_REVIEWS = [
    "Absolutely love this product, works perfectly and delivery was on time",
    "Excellent quality, worth every rupee, highly recommend to everyone",
    "Super fast delivery, product is exactly as described, very happy",
    "Best purchase I have made this year, quality is outstanding",
    "Great value for money, works perfectly, packaging was also very good",
    "Very happy with this purchase, product is durable and looks great",
    "Superb product, delivered within 2 days, packaging was neat and clean",
    "Bahut accha product hai, quality is very good, will buy again",
    "Excellent item, works as described, customer service was also helpful",
    "Perfect product, no issues at all, delivery was faster than expected",
    "Amazing quality, looks even better in person, totally worth the price",
    "Very satisfied with the purchase, product is genuine and works great",
    "Fantastic product, delivered quickly, well packed and no damage",
    "Top quality item, exceeded my expectations, will recommend to friends",
    "Great product at an affordable price, works exactly as advertised",
    "Very good quality product, fast shipping, happy with the purchase",
    "Excellent build quality, easy to use, perfectly matches the description",
    "Love this product, using it daily, no complaints at all",
    "Wonderful product, great quality, arrived before the expected date",
    "Perfect item for the price, highly satisfied, will order again",
    "Outstanding product, works brilliantly, packing was also excellent",
    "Very impressed with the quality, fast delivery, great experience overall",
    "Good product, genuine item, no issues, recommended for everyone",
    "Brilliant product, works as expected, very happy with this purchase",
    "Superb quality and fast delivery, totally worth the money spent",
    "Very good product, easy setup, works perfectly fine every day",
    "Excellent purchase, product is durable and of very high quality",
    "Happy with the product, delivery was on time, packaging was secure",
    "Great product, works well, no defects found, satisfied with purchase",
    "Wonderful experience, product quality is top notch, fast delivery",
]

NEGATIVE_REVIEWS = [
    "Worst product ever, stopped working after just two days, very disappointed",
    "Very poor quality, not worth the money, do not buy this product",
    "Product arrived damaged, packaging was broken, very bad experience",
    "Completely useless product, nothing like the description, want refund",
    "Terrible quality, broke within a week, customer support did not help",
    "Very disappointed, product is fake, not genuine at all, avoid this",
    "Worst purchase ever, product is defective, return process is very difficult",
    "Do not buy this product, quality is pathetic, total waste of money",
    "Product stopped working after first use, very bad quality, disappointed",
    "Received wrong item, seller did not respond, very bad experience overall",
    "Very poor build quality, product looks nothing like the photos shown",
    "Completely waste of money, product broke immediately, no customer support",
    "Bad product, bad packaging, bad delivery, overall terrible experience",
    "Not working properly, tried everything, still not functioning correctly",
    "Very unhappy with this purchase, quality is very poor, not recommended",
    "Product is defective, returned it immediately, very bad quality item",
    "Cheated by the seller, product is not genuine, please avoid this seller",
    "Worst experience, product damaged on arrival, no response from seller",
    "Total waste of money, product is useless, nothing like description",
    "Very bad quality, broke after few days, do not recommend this product",
    "Extremely disappointed, product did not work at all from day one",
    "Pathetic quality, looks cheap, not worth even half the price charged",
    "Product is completely fake, not original at all, very bad purchase",
    "Horrible experience, delayed delivery and damaged product, avoid",
    "Very poor product, misleading description, returned immediately",
    "Do not waste your money on this, quality is absolutely terrible",
    "Product is broken, seller not responding, very frustrated with experience",
    "Worst product quality I have ever seen, complete waste of money",
    "Defective product delivered, replacement taking too long, very unhappy",
    "Very bad experience, product not as shown, packaging also very poor",
]

NEUTRAL_REVIEWS = [
    "Product is okay, nothing special, works as described, average quality",
    "Decent product for the price, not great not bad, average experience",
    "It is fine, works as expected, nothing exceptional about this product",
    "Average quality product, delivery was on time, packaging was okay",
    "Product is acceptable, matches the description, neither good nor bad",
    "Okay product, serves the purpose, nothing to complain about really",
    "Average product, expected better quality for the price, still usable",
    "Product works fine, nothing amazing, just an average item overall",
    "Decent purchase, product is okay, delivery was average, nothing special",
    "It is what it is, average quality, works for basic use only",
    "Product is satisfactory, not the best quality but serves the purpose",
    "Okay experience, product is average, packaging could have been better",
    "Nothing special about this product, average quality, works fine though",
    "Moderate quality, product is functional, delivery was on time",
    "Average item, expected more for the price, but it is usable",
    "Product is decent, not outstanding, works as described in listing",
    "Satisfactory product, nothing to rave about, delivery was okay",
    "Okay purchase, product is functional, quality is just about average",
    "Product works, packaging was fine, nothing impressive or disappointing",
    "Average experience overall, product is acceptable, nothing more to say",
    "Decent quality for daily use, not premium but works fine for now",
    "Product is okay, got what I paid for, no major issues found",
    "Fair quality product, delivery was reasonable, packaging was standard",
    "It serves its purpose, nothing special, average product overall",
    "Product is functional, quality is average, delivery time was okay",
    "Reasonable product for the price, not great quality but works fine",
    "Okay item, neither impressed nor disappointed, average all around",
    "Product works as described, quality is average, delivery was fine",
    "Nothing exceptional, just an average product, works for basic needs",
    "Satisfactory purchase, product is decent, expected slightly better quality",
]

PRODUCTS = [
    ("boAt Airdopes 141", "electronics"),
    ("Redmi Note 13 Cover", "mobile_accessories"),
    ("Prestige Pressure Cooker 5L", "home_appliances"),
    ("Libas Kurti Set", "clothing"),
    ("Aashirvaad Atta 10kg", "grocery"),
    ("NoiseFit Smart Watch", "electronics"),
    ("Mivi 65W Charger", "mobile_accessories"),
    ("Bajaj Mixer Grinder", "home_appliances"),
    ("Biba Palazzo Set", "clothing"),
    ("Tata Sampann Turmeric", "grocery"),
    ("Mi Power Bank 20000mAh", "electronics"),
    ("Spigen Back Cover", "mobile_accessories"),
    ("Philips Air Fryer", "home_appliances"),
    ("Roadster Cotton Shirt", "clothing"),
    ("Fortune Sunflower Oil 5L", "grocery"),
    ("Boat Rockerz 255", "electronics"),
    ("Zebronics Earphone", "mobile_accessories"),
    ("Havells Kettle", "home_appliances"),
    ("W for Woman Dress", "clothing"),
    ("Patanjali Honey 500g", "grocery"),
]


def generate(rows_per_class: int = 200, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    records = []
    review_id = 1

    for sentiment, templates, rating_pool in [
        ("positive", POSITIVE_REVIEWS, [4, 5]),
        ("negative", NEGATIVE_REVIEWS, [1, 2]),
        ("neutral",  NEUTRAL_REVIEWS,  [3]),
    ]:
        for i in range(rows_per_class):
            product, category = random.choice(PRODUCTS)
            base_review = templates[i % len(templates)]
            # Add product mention for variety
            review = f"{base_review}. Bought {product}."
            records.append({
                "review_id":    f"SYN-{review_id:04d}",
                "product_name": product,
                "category":     category,
                "review_text":  review,
                "rating":       random.choice(rating_pool),
                "sentiment":    sentiment,
                "source":       "synthetic",
            })
            review_id += 1

    df = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> int:
    df = generate(rows_per_class=200, seed=42)

    print("Class distribution:")
    print(df["sentiment"].value_counts())
    print(f"Total rows: {len(df)}")

    out_path = project_path("data/raw/indian_reviews_600.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d rows to %s", len(df), out_path)
    print(f"\nSaved to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
