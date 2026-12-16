"""Confidence computation and low-confidence warnings for predictions."""

from __future__ import annotations

import math

from src.utils import load_yaml_config


def softmax_confidences(logits: list[float]) -> list[float]:
    """Convert raw logits to class probabilities using a numerically safe softmax."""
    if not logits:
        return []
    peak = max(logits)
    exponents = [math.exp(value - peak) for value in logits]
    total = sum(exponents)
    return [value / total for value in exponents]


def confidence_warning(confidence: float, threshold: float | None = None) -> bool:
    """Return True when confidence is below the configured warning threshold.

    The threshold defaults to ``inference.confidence_warning_threshold`` in
    config/model_config.yaml (0.60). Confidence values are clamped to [0, 1].
    """
    if threshold is None:
        threshold = load_yaml_config("model_config.yaml")["inference"][
            "confidence_warning_threshold"
        ]
    confidence = min(max(float(confidence), 0.0), 1.0)
    return confidence < float(threshold)
