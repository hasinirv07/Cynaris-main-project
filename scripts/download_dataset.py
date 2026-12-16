"""Dataset acquisition helper.

Responsibilities:
1. Register a user-provided real dataset CSV by copying it into data/raw/.
2. Generate the clearly-labelled SYNTHETIC sample dataset used for pipeline
   testing when no real dataset is available.

The script never fabricates data that is presented as real customer reviews:
every synthetic row carries ``source=synthetic`` and the generator only
combines documented phrase templates.

Usage (from the project root):
    python scripts/download_dataset.py --input path/to/real_reviews.csv
    python scripts/download_dataset.py --generate-sample
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.utils import get_logger, load_yaml_config, project_path  # noqa: E402

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Synthetic sample generation (documented templates, not real reviews)
# ---------------------------------------------------------------------------
PRODUCTS_BY_CATEGORY = {
    "electronics": ["NoiseFit Smart Watch", "boAt Airdopes", "Mi Power Bank 20000mAh"],
    "clothing": ["Libas Kurti Set", "Roadster Cotton Shirt", "Biba Palazzo"],
    "grocery": ["Aashirvaad Atta 5kg", "Tata Sampann Turmeric", "Fortune Sunflower Oil"],
    "home_appliances": ["Prestige Pressure Cooker", "Philips Mixer Grinder", "Bajaj Electric Kettle"],
    "mobile_accessories": ["Mivi 65W Charger", "Spigen Back Cover", "Zebronics Earphone"],
}

POSITIVE_TEMPLATES = [
    "Absolutely {adj} product, delivery was quick and packing was neat",
    "Bahut accha product hai, working perfectly since {days} days",
    "Great value for the price, would recommend to friends",
    "Excellent build quality and it arrived before the expected date",
    "Superb experience, this is my second purchase of the same item",
    "Value for money product with good after-sales support",
]
NEUTRAL_TEMPLATES = [
    "Product is okay, {detail}, works as described",
    "Theka hai ki product average hai, neither good nor bad",
    "It serves the purpose, but the packaging could be better",
    "Average quality for the price, delivery was on time though",
    "Product matches the description, nothing more to add",
    "It's fine for daily use but nothing exceptional",
]
NEGATIVE_TEMPLATES = [
    "Product stopped working within {days} days, very disappointed",
    "Worst purchase, item was damaged on arrival and support did not respond",
    "Quality bahut kharab hai, do not buy this product",
    "The item does not match the description at all, waiting for refund",
    "Poor build quality and the courier delayed the replacement",
    "Completely useless, the strap broke in the first week itself",
]

ADJECTIVES = ["excellent", "wonderful", "reliable", "superb"]
DETAILS = ["the colour is slightly different", "the size runs small", "the finish is basic"]
DAYS = [2, 5, 10]

# Rotating context notes keep every generated review unique after cleaning
# (the cleaner legitimately drops duplicate review_text values).
CONTEXT_NOTES = [
    "Purchased in black",
    "Size fits well",
    "Bought during the festive sale",
    "Packaging was standard",
    "Delivered to Bengaluru",
    "Delivered to Jaipur",
    "Gifted to a family member",
    "Using it every day",
    "Bought two units",
    "Ordered a replacement earlier",
    "Recommended by a friend",
    "Second order this month",
]

NOISE_WRAPPERS = [
    "{text}",                                  # clean
    "  {text}  ",                              # stray whitespace
    "<br/>{text} &amp; thanks",                # HTML noise
    "{text} visit https://example-shop.in/product for details",  # URL noise
    "{text} 🙂",                               # emoji noise
]


def generate_synthetic_reviews(rows_per_class: int = 30, seed: int = 42) -> pd.DataFrame:
    """Build the synthetic sample dataset from documented phrase templates.

    Rows include deliberate noise (HTML, URLs, emoji, extra whitespace) so the
    cleaning pipeline is exercised by realistic dirty input. Ratings are kept
    consistent with the sentiment template used (documented label mapping).
    """
    rng_gens: dict[str, tuple[int, list[str], list[int]]] = {
        "positive": (5, POSITIVE_TEMPLATES, [4, 5]),
        "neutral": (3, NEUTRAL_TEMPLATES, [3]),
        "negative": (1, NEGATIVE_TEMPLATES, [1, 2]),
    }

    records: list[dict] = []
    review_id = 1
    categories = list(PRODUCTS_BY_CATEGORY)
    for sentiment, (rating, templates, rating_pool) in rng_gens.items():
        for index in range(rows_per_class):
            category = categories[index % len(categories)]
            product = PRODUCTS_BY_CATEGORY[category][index % len(PRODUCTS_BY_CATEGORY[category])]
            template = templates[index % len(templates)]
            text_core = template.format(
                adj=ADJECTIVES[index % len(ADJECTIVES)],
                detail=DETAILS[index % len(DETAILS)],
                days=DAYS[index % len(DAYS)],
            )
            note = CONTEXT_NOTES[index % len(CONTEXT_NOTES)]
            text_core = f"Review of {product}: {text_core}. {note}."
            wrapper = NOISE_WRAPPERS[(index + len(sentiment)) % len(NOISE_WRAPPERS)]
            records.append(
                {
                    "review_id": f"SYN-{review_id:04d}",
                    "product_name": product,
                    "category": category,
                    "review_text": wrapper.format(text=text_core),
                    "rating": rating_pool[index % len(rating_pool)],
                    "sentiment": sentiment,
                    "source": "synthetic",
                }
            )
            review_id += 1

    df = pd.DataFrame.from_records(records)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info("Generated %d synthetic sample rows (source=synthetic)", len(df))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Register or generate datasets")
    parser.add_argument("--input", type=str, help="Path to a real review CSV to register")
    parser.add_argument(
        "--generate-sample", action="store_true", help="Regenerate the synthetic sample CSV"
    )
    args = parser.parse_args()

    if not args.input and not args.generate_sample:
        parser.print_help()
        print(
            "\nNo action requested. Either pass --input <real.csv> or --generate-sample.\n"
            "Real dataset options for Indian e-commerce reviews to obtain manually "
            "(download and place the CSV yourself, then register it with --input):\n"
            "  - Kaggle: 'Flipkart Products Customer Reviews' datasets (CSV export)\n"
            "  - Kaggle: Indian product review sentiment datasets with rating columns\n"
            "Required columns: review_id, product_name, category, review_text, rating,\n"
            "sentiment (sentiment may be absent; it will be derived from rating).\n"
            "Never present synthetic sample rows as real customer reviews."
        )
        return 0

    if args.input:
        source = Path(args.input).expanduser().resolve()
        if not source.exists():
            logger.error("Provided dataset path does not exist: %s", source)
            return 1
        target_dir = project_path("data/raw")
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / source.name
        shutil.copyfile(source, target)
        logger.info("Registered dataset %s -> %s", source, target)

    if args.generate_sample:
        config = load_yaml_config("config.yaml")
        seed = config["reproducibility"]["seed"]
        df = generate_synthetic_reviews(seed=seed)
        sample_path = project_path(config["paths"]["sample_data"])
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(sample_path, index=False, encoding="utf-8")
        logger.info("Wrote synthetic sample dataset to %s", sample_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
