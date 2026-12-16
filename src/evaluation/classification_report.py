"""Structured classification report and its markdown rendering."""

from __future__ import annotations

from collections import Counter

from src.evaluation.metrics import classification_metrics


def build_classification_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """Combine metric blocks with per-class support into one report dictionary."""
    metrics = classification_metrics(y_true, y_pred, labels)
    support = Counter(y_true)
    for label in labels:
        metrics["per_class"][label]["support"] = support.get(label, 0)
    return {"labels": labels, "metrics": metrics}


def report_to_markdown(report: dict) -> str:
    """Render the classification report dictionary as a markdown table."""
    metrics = report["metrics"]
    lines = [
        "| label | precision | recall | f1 | support |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label in report["labels"]:
        per_class = metrics["per_class"][label]
        lines.append(
            f"| {label} | {per_class['precision']:.3f} | {per_class['recall']:.3f} "
            f"| {per_class['f1']:.3f} | {per_class['support']} |"
        )
    lines.append("")
    lines.append(
        f"Overall: accuracy={metrics['accuracy']:.3f}, macro_f1={metrics['macro_f1']:.3f}, "
        f"weighted_f1={metrics['weighted_f1']:.3f}"
    )
    return "\n".join(lines)


def save_report_csv(report: dict, output_path) -> "Path":
    """Write the per-class report table to CSV."""
    import csv
    from pathlib import Path

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "precision", "recall", "f1", "support"])
        for label in report["labels"]:
            per_class = report["metrics"]["per_class"][label]
            writer.writerow(
                [label, per_class["precision"], per_class["recall"], per_class["f1"], per_class["support"]]
            )
    return target
