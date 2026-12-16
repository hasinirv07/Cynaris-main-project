"""Evaluate the active model backend on the held-out test split.

Usage: python scripts/evaluate_model.py
Writes reports/metrics/evaluation_summary.json, classification_report.csv and
reports/figures/confusion_matrix.png (+ loss curves when training logs exist).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import EvaluationPipeline  # noqa: E402
from src.utils import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> int:
    try:
        summary = EvaluationPipeline().run()
    except RuntimeError as exc:
        logger.error("Evaluation aborted: %s", exc)
        return 1
    except FileNotFoundError as exc:
        logger.error("Evaluation aborted: %s", exc)
        return 1

    print(summary["classification_report_markdown"])
    print(f"Backend evaluated: {summary['backend']} ({summary['model_version']})")
    print(f"Dataset source: {summary['dataset_source']} (synthetic sample unless a real dataset was registered)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
