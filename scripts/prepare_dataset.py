"""End-to-end dataset preparation: load -> validate -> clean -> split -> save.

Usage (from the project root):
    python scripts/prepare_dataset.py                  # uses synthetic sample
    python scripts/prepare_dataset.py --input data/raw/reviews.csv

Outputs:
    data/processed/train_reviews.csv
    data/processed/validation_reviews.csv
    data/processed/test_reviews.csv
    reports/metrics/data_summary.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_cleaner import DataCleaner  # noqa: E402
from src.data.data_loader import ReviewDataLoader  # noqa: E402
from src.data.dataset_splitter import stratified_split  # noqa: E402
from src.utils import get_logger, load_yaml_config, project_path, save_json, utc_timestamp  # noqa: E402

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare train/validation/test datasets")
    parser.add_argument("--input", type=str, default=None, help="Raw review CSV to prepare")
    args = parser.parse_args()

    config = load_yaml_config("config.yaml")
    seed = config["reproducibility"]["seed"]

    loader = ReviewDataLoader(config, seed=seed)
    input_path = args.input or config["paths"]["sample_data"]
    if args.input is None:
        logger.warning(
            "No --input given: using the SYNTHETIC sample dataset (%s)", input_path
        )

    df, validation_report = loader.load_csv(input_path)

    cleaner = DataCleaner(config["cleaning"])
    df_clean, cleaning_stats = cleaner.clean(df)

    split_cfg = config["splitting"]
    split = stratified_split(
        df_clean,
        train_fraction=split_cfg["train_fraction"],
        validation_fraction=split_cfg["validation_fraction"],
        seed=seed,
    )

    processed_dir = project_path(config["paths"]["processed_data"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs = config["outputs"]
    split.train.to_csv(processed_dir / outputs["train_file"], index=False, encoding="utf-8")
    split.validation.to_csv(
        processed_dir / outputs["validation_file"], index=False, encoding="utf-8"
    )
    split.test.to_csv(processed_dir / outputs["test_file"], index=False, encoding="utf-8")

    summary = {
        "generated_at": utc_timestamp(),
        "input": str(input_path),
        "dataset_source": (
            "synthetic_sample" if args.input is None else "user_provided_csv"
        ),
        "validation": validation_report.to_dict(),
        "cleaning": cleaning_stats.to_dict(),
        "split_sizes": split.to_dict(),
        "class_distribution": split.class_distribution(),
        "label_mapping": {
            "rating<=2": "negative",
            "rating==3": "neutral",
            "rating>=4": "positive",
        },
    }
    summary_path = project_path(config["paths"]["reports_metrics"]) / outputs["data_summary_file"]
    save_json(summary, summary_path)

    logger.info("Wrote split CSVs to %s", processed_dir)
    logger.info("Wrote data summary to %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
