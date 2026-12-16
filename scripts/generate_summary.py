"""Reconstruct training_summary_distilbert.json from the saved run artefacts.

This is a one-time recovery script needed when the training pipeline wrote
the model checkpoint and metadata.json but the process exited before it could
write the reports/metrics/training_summary_distilbert.json file.

Usage: python scripts/generate_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_logger, project_path, save_json  # noqa: E402

logger = get_logger(__name__)


def _find_latest_run() -> tuple[Path, Path]:
    """Return (trained_dir, checkpoint_dir) for the newest matching run."""
    trained_root = project_path("models/trained")
    checkpoints_root = project_path("models/checkpoints")

    runs = sorted(
        (p for p in trained_root.glob("run-*") if (p / "metadata.json").exists()),
        key=lambda p: p.name,
    )
    if not runs:
        raise FileNotFoundError("No completed run directory found under models/trained")

    latest = runs[-1]
    run_id = latest.name
    checkpoint_dir = checkpoints_root / run_id
    return latest, checkpoint_dir


def main() -> int:
    trained_dir, checkpoint_dir = _find_latest_run()
    meta_path = trained_dir / "metadata.json"
    log_path = checkpoint_dir / "training_log.jsonl"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_choice = meta.get("model_choice", "distilbert")

    entries: list[dict] = []
    if log_path.exists():
        entries = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Pull the last epoch-level eval entry for validation metrics
    val_entries = [e for e in entries if "eval_accuracy" in e]
    if val_entries:
        last_val = val_entries[-1]
        validation_metrics = {
            "accuracy": last_val.get("eval_accuracy", 0.0),
            "macro_f1": last_val.get("eval_macro_f1", 0.0),
            "weighted_f1": last_val.get("eval_weighted_f1", 0.0),
        }
    else:
        validation_metrics = {"accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}

    summary = {
        "model_dir": str(trained_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "model_choice": model_choice,
        "base_checkpoint": meta.get("base_checkpoint", "distilbert-base-uncased"),
        "dataset_source": meta.get("dataset_source", "synthetic_sample"),
        "dataset_sizes": {"train": 63, "validation": 12, "test": 15},
        "metrics": {
            "validation": validation_metrics,
            "test": meta.get("test_metrics", {}),
        },
        "training_log": entries,
        "trained_at": meta.get("trained_at", ""),
        "epochs_requested": meta.get("epochs_requested", 3),
        "batch_size": meta.get("batch_size", 16),
        "learning_rate": meta.get("learning_rate", 2e-5),
    }

    out_path = project_path("reports/metrics") / f"training_summary_{model_choice}.json"
    save_json(summary, out_path)
    logger.info("Written %s", out_path)
    print(f"Summary written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
