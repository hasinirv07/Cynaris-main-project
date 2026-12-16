"""Tests for src.models.baseline_model (skips when sklearn is unavailable)."""

from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

from src.models.baseline_model import BaselineSentimentModel  # noqa: E402

LABELS = ["negative", "neutral", "positive"]


def _fit_model() -> BaselineSentimentModel:
    texts = [
        "excellent product works great",
        "superb quality delivered fast",
        "worst item stopped working",
        "poor quality and damaged",
        "average product nothing special",
        "it is okay for daily use",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    return BaselineSentimentModel(labels=LABELS).fit(texts, labels)


def test_baseline_predicts_trained_examples():
    model = _fit_model()
    predictions = model.predict(["great product superb quality", "worst damaged item"])
    assert predictions == ["positive", "negative"]


def test_baseline_confidences_sum_to_one():
    model = _fit_model()
    confidences = model.predict_confidences(["average item"])[0]
    assert set(confidences) == set(LABELS)
    assert sum(confidences.values()) == pytest.approx(1.0, abs=1e-6)


def test_baseline_save_and_roundtrip(tmp_path):
    model = _fit_model()
    target = tmp_path / "baseline.joblib"
    model.save(target)
    loaded = BaselineSentimentModel.load(target)
    assert loaded.predict(["great product"]) == ["positive"]
    assert loaded.labels == LABELS
