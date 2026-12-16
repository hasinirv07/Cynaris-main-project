"""End-to-end evaluation of whatever model backend is available.

Evaluates the active predictor on the held-out test split, writes metric JSON,
per-class CSV, a confusion matrix figure, and (when training logs exist)
training/validation loss figures from the recorded JSONL logs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.classification_report import (
    build_classification_report,
    report_to_markdown,
    save_report_csv,
)
from src.evaluation.confusion_matrix import (
    compute_confusion_matrix,
    save_confusion_matrix_png,
)
from src.inference.predictor import get_shared_predictor
from src.utils import get_logger, load_yaml_config, project_path, save_json, utc_timestamp

logger = get_logger(__name__)

LABELS = ["negative", "neutral", "positive"]


class EvaluationPipeline:
    """Evaluate the active backend against labelled test data."""

    def __init__(self, predictor=None):
        self.predictor = predictor or get_shared_predictor()
        self.config = load_yaml_config("config.yaml")

    def run(self, test_df: pd.DataFrame | None = None) -> dict:
        """Execute evaluation and persist reports/figures; returns the summary."""
        if not self.predictor.ready:
            raise RuntimeError("No model backend available; train a model before evaluating")

        if test_df is None:
            processed_dir = project_path(self.config["paths"]["processed_data"])
            test_path = processed_dir / self.config["outputs"]["test_file"]
            if not test_path.exists():
                raise FileNotFoundError("Test split missing; run scripts/prepare_dataset.py first")
            test_df = pd.read_csv(test_path)

        y_true = test_df["sentiment"].astype(str).tolist()
        predictions = [self.predictor.predict(text)["sentiment"] for text in test_df["review_text"].astype(str)]

        report = build_classification_report(y_true, predictions, LABELS)
        matrix = compute_confusion_matrix(y_true, predictions, LABELS)

        figures_dir = project_path(self.config["paths"]["reports_figures"])
        metrics_dir = project_path(self.config["paths"]["reports_metrics"])

        confusion_path = save_confusion_matrix_png(matrix, LABELS, figures_dir / "confusion_matrix.png")
        report_csv_path = save_report_csv(report, metrics_dir / "classification_report.csv")
        self._save_loss_figures(figures_dir)

        summary = {
            "evaluated_at": utc_timestamp(),
            "backend": self.predictor.backend,
            "model_version": self.predictor.model_version,
            "dataset_source": "synthetic_sample",
            "test_rows": len(test_df),
            "metrics": report["metrics"],
            "confusion_matrix": matrix,
            "artefacts": {
                "confusion_matrix_png": str(confusion_path) if confusion_path else None,
                "classification_report_csv": str(report_csv_path),
            },
            "classification_report_markdown": report_to_markdown(report),
        }
        save_json(summary, metrics_dir / "evaluation_summary.json")
        logger.info("Evaluation finished for backend=%s over %d rows", self.predictor.backend, len(test_df))
        return summary

    def _save_loss_figures(self, figures_dir: Path) -> None:
        """Plot epoch loss curves from recorded training_log.jsonl files when present."""
        checkpoints_root = project_path(self.config["paths"]["model_checkpoints"])
        logs = sorted(checkpoints_root.rglob("training_log.jsonl"))
        if not logs:
            logger.info("No training logs found; loss figures skipped")
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:  # pragma: no cover - dependency guard
            return

        entries = [
            json.loads(line)
            for log_path in logs
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not entries:
            return

        train = [(e["epoch"], e["loss"]) for e in entries if "loss" in e]
        validation = [(e["epoch"], e["eval_loss"]) for e in entries if "eval_loss" in e]

        figure, axis = plt.subplots(figsize=(7, 4))
        if train:
            axis.plot(*zip(*train), label="training loss")
        if validation:
            axis.plot(*zip(*validation), label="validation loss")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title("Training and validation loss")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figures_dir / "loss_curves.png", dpi=150)
        plt.close(figure)
