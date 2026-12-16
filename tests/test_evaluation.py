"""Tests for src.evaluation.metrics (pure Python, no heavy dependencies)."""

from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    accuracy,
    classification_metrics,
    macro_f1,
    per_class_metrics,
    weighted_f1,
)

LABELS = ["negative", "neutral", "positive"]


def test_accuracy_perfect_and_partial():
    assert accuracy(["a", "a"], ["a", "a"]) == 1.0
    assert accuracy(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(2 / 3)


def test_accuracy_rejects_mismatched_or_empty_inputs():
    with pytest.raises(ValueError):
        accuracy(["a"], [])
    with pytest.raises(ValueError):
        accuracy([], [])


def test_macro_f1_perfect_predictions():
    y_true = ["negative", "neutral", "positive"]
    assert macro_f1(y_true, y_true, LABELS) == pytest.approx(1.0)


def test_macro_f1_zero_when_never_correct_for_a_class():
    y_true = ["negative", "neutral", "positive"]
    y_pred = ["positive", "positive", "positive"]
    score = macro_f1(y_true, y_pred, LABELS)
    assert 0.0 < score < 1.0


def test_weighted_f1_reweights_by_class_support():
    y_true = ["negative"] * 4 + ["neutral"]
    y_pred = ["negative"] * 3 + ["neutral", "neutral"]  # 3/4 negative, 0/1 neutral
    score = weighted_f1(y_true, y_pred, LABELS)
    assert 0.0 < score < 1.0


def test_per_class_metrics_values():
    y_true = ["negative", "negative", "neutral", "positive"]
    y_pred = ["negative", "positive", "neutral", "positive"]
    negative = per_class_metrics(y_true, y_pred, "negative")
    assert negative["precision"] == pytest.approx(1.0)
    assert negative["recall"] == pytest.approx(0.5)
    assert negative["f1"] == pytest.approx(2 / 3)


def test_classification_metrics_structure():
    y_true = ["negative", "neutral", "positive"]
    metrics = classification_metrics(y_true, y_true, LABELS)
    assert set(metrics) == {"accuracy", "macro_f1", "weighted_f1", "per_class"}
    assert set(metrics["per_class"]) == set(LABELS)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_metrics_detect_majority_class_failure():
    y_true = ["negative", "negative", "neutral", "positive"]
    y_pred = ["negative"] * 4
    metrics = classification_metrics(y_true, y_pred, LABELS)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["macro_f1"] < metrics["accuracy"]
