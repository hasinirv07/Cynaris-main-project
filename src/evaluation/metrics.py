"""Pure-Python classification metrics (no sklearn dependency).

Implemented manually so the trainer, evaluation pipeline and tests share one
deterministic definition of accuracy, precision, recall and F1.
"""

from __future__ import annotations

from collections import Counter


def accuracy(y_true: list, y_pred: list) -> float:
    """Fraction of exact label matches."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("Cannot compute accuracy on empty inputs")
    matches = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    return matches / len(y_true)


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def macro_f1(y_true: list, y_pred: list, labels: list) -> float:
    """Unweighted mean of per-class F1 scores."""
    f1_values = [per_class_metrics(y_true, y_pred, label)["f1"] for label in labels]
    return _safe_divide(sum(f1_values), len(f1_values))


def weighted_f1(y_true: list, y_pred: list, labels: list) -> float:
    """Support-weighted mean of per-class F1 scores."""
    support = Counter(y_true)
    weighted = sum(
        per_class_metrics(y_true, y_pred, label)["f1"] * support.get(label, 0) for label in labels
    )
    total = sum(support.values())
    return _safe_divide(weighted, total)


def per_class_metrics(y_true: list, y_pred: list, label) -> dict:
    """Precision, recall and F1 for one label against the remaining classes."""
    true_positive = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
    false_positive = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
    false_negative = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def classification_metrics(y_true: list, y_pred: list, labels: list) -> dict:
    """Full metric dictionary used by training summaries and API reporting."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "weighted_f1": weighted_f1(y_true, y_pred, labels),
        "per_class": {
            str(label): per_class_metrics(y_true, y_pred, label) for label in labels
        },
    }
