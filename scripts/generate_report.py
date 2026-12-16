"""Assemble reports/final_report.md from every metrics artefact present.

Usage: python scripts/generate_report.py
The report quotes only recorded artefacts and always restates the dataset
source, so synthetic-sample numbers cannot be mistaken for real-data results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_logger, project_path  # noqa: E402

logger = get_logger(__name__)

METRICS_FILES = [
    "data_summary.json",
    "training_summary_baseline.json",
    "training_summary_distilbert.json",
    "training_summary_bert.json",
    "evaluation_summary.json",
]


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        logger.warning("Could not parse %s", path)
        return None


def _render_split_metrics(metrics_block: dict) -> str:
    """Render split-keyed metric dictionaries and flat metric dictionaries.

    Training summaries store {"validation": {...}, "test": {...}} while the
    evaluation summary stores flat floats ({"accuracy": 0.9, ...}), so both
    shapes are handled.
    """
    lines = ["| split | accuracy | macro f1 | weighted f1 |", "| --- | --- | --- | --- |"]
    split_rows: dict[str, dict] = {}
    for key, value in metrics_block.items():
        if isinstance(value, dict):
            split_rows[key] = value
    if split_rows:
        for split_name, values in split_rows.items():
            lines.append(
                f"| {split_name} | {values.get('accuracy', 0):.3f} "
                f"| {values.get('macro_f1', 0):.3f} | {values.get('weighted_f1', 0):.3f} |"
            )
    else:
        lines.append(
            f"| evaluated | {metrics_block.get('accuracy', 0):.3f} "
            f"| {metrics_block.get('macro_f1', 0):.3f} | {metrics_block.get('weighted_f1', 0):.3f} |"
        )
    return "\n".join(lines)


def main() -> int:
    metrics_dir = project_path("reports/metrics")
    figures_dir = project_path("reports/figures")
    sections: list[str] = [
        "# Final Project Report — sentiment-analysis-india",
        "",
        "Generated from recorded artefacts only. Unavailable sections state so explicitly.",
        "",
    ]

    for file_name in METRICS_FILES:
        payload = _load(metrics_dir / file_name)
        title = file_name.replace(".json", "").replace("_", " ").title()
        sections.append(f"## {title}")
        if payload is None:
            sections.append("_Not available yet: no recorded artefact for this section._")
        else:
            dataset_source = payload.get("dataset_source", payload.get("input", "unknown"))
            sections.append(f"- Dataset source recorded in artefact: `{dataset_source}`")
            if "split_sizes" in payload:
                sections.append(f"- Split sizes: {payload['split_sizes']}")
            if "cleaning" in payload:
                sections.append(f"- Cleaning statistics: {payload['cleaning']}")
            metrics_block = payload.get("metrics")
            if metrics_block:
                sections.append(_render_split_metrics(metrics_block))
            confusion = payload.get("confusion_matrix")
            if confusion:
                sections.append("\nConfusion matrix (rows = true label, columns = predicted):")
                sections.append("```json")
                sections.append(json.dumps(confusion, indent=2))
                sections.append("```")
            report_markdown = payload.get("classification_report_markdown")
            if report_markdown:
                sections.append(report_markdown)
        sections.append("")

    sections.extend(
        [
            "## Figures",
            f"- Confusion matrix: `{figures_dir / 'confusion_matrix.png'}` (present when evaluation ran)",
            f"- Loss curves: `{figures_dir / 'loss_curves.png'}` (present when transformer training logs exist)",
            "",
            "## Data provenance statement",
            "Unless a real dataset was registered via `scripts/download_dataset.py --input`, every "
            "metric in this report was computed on the SYNTHETIC sample dataset whose rows carry "
            "`source=synthetic`. Such metrics validate the pipeline and must not be presented as "
            "real-world model performance.",
            "",
            "## Demo recording checklist",
            "1. Show `python scripts/prepare_dataset.py` producing stratified splits and the data summary.",
            "2. Show `python scripts/train_model.py --model distilbert` (and the baseline for comparison).",
            "3. Show `python scripts/evaluate_model.py` outputs: metrics JSON, CSV report, confusion matrix.",
            "4. Start the API (`python scripts/run_api.py`) and demo /health, /predict, /predict/batch, "
            "/model/info, /analytics, /history via Swagger UI.",
            "5. Run the Streamlit dashboard (`streamlit run frontend/app.py`) and demo single review, "
            "bulk CSV analysis, analytics, history and model information pages.",
            "6. Close by stating the dataset source and which backend produced each demonstrated result.",
        ]
    )

    target = project_path("reports/final_report.md")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(sections) + "\n", encoding="utf-8")
    logger.info("Final report written to %s", target)
    print(f"Final report written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
