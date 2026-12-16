"""Train a sentiment model: transformer (distilbert|bert) or classical baseline.

Usage (from the project root, after scripts/prepare_dataset.py has produced
data/processed splits):
    python scripts/train_model.py --model distilbert
    python scripts/train_model.py --model bert
    python scripts/train_model.py --model baseline

If no real dataset has been registered, training runs on the SYNTHETIC sample
splits; every summary file records dataset_source accordingly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.models import BaselineSentimentModel  # noqa: E402
from src.training import TrainingConfig, TrainingPipeline  # noqa: E402
from src.utils import get_logger, load_yaml_config, project_path, save_json, utc_timestamp  # noqa: E402

logger = get_logger(__name__)


def load_split(path: Path) -> pd.DataFrame:
    """Read a processed split CSV, failing loudly when missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run scripts/prepare_dataset.py before training"
        )
    return pd.read_csv(path)


def train_baseline(train_df, validation_df, test_df, config: dict) -> dict:
    """Fit, evaluate and persist the TF-IDF + logistic-regression baseline."""
    labels = config["data"]["allowed_labels"]
    model = BaselineSentimentModel(labels=labels)
    model.fit(train_df["review_text"].astype(str).tolist(), train_df["sentiment"].tolist())

    validation_pred = model.predict(validation_df["review_text"].astype(str).tolist())
    test_pred = model.predict(test_df["review_text"].astype(str).tolist())

    from src.evaluation.metrics import classification_metrics

    metrics = {
        "validation": classification_metrics(
            validation_df["sentiment"].tolist(), validation_pred, labels
        ),
        "test": classification_metrics(test_df["sentiment"].tolist(), test_pred, labels),
    }

    model_path = model.save(
        project_path(config["paths"]["models_trained"]) / "baseline_model.joblib"
    )
    summary = {
        "model_dir": str(model_path),
        "model_choice": "baseline",
        "dataset_source": "synthetic_sample",
        "dataset_sizes": {
            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
        },
        "metrics": metrics,
        "trained_at": utc_timestamp(),
    }
    save_json(
        summary,
        project_path(config["paths"]["reports_metrics"]) / "training_summary_baseline.json",
    )
    logger.info("Baseline training finished; metrics written")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a sentiment model")
    parser.add_argument("--model", choices=["distilbert", "bert", "baseline"], default="distilbert")
    args = parser.parse_args()

    config = load_yaml_config("config.yaml")
    processed_dir = project_path(config["paths"]["processed_data"])
    outputs = config["outputs"]

    train_df = load_split(processed_dir / outputs["train_file"])
    validation_df = load_split(processed_dir / outputs["validation_file"])
    test_df = load_split(processed_dir / outputs["test_file"])

    dataset_source = "synthetic_sample"  # the only dataset shipped with the repo
    logger.warning(
        "Training dataset source: %s (register a real dataset via "
        "scripts/download_dataset.py --input to change this)", dataset_source
    )

    if args.model == "baseline":
        train_baseline(train_df, validation_df, test_df, config)
        return 0

    training_config = TrainingConfig.from_yaml(model_choice=args.model, config=config)
    pipeline = TrainingPipeline(training_config, dataset_source=dataset_source)
    summary = pipeline.run(train_df, validation_df, test_df)
    print(f"Trained model saved to: {summary['model_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
