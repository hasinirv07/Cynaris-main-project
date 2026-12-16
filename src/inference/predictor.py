"""Unified sentiment predictor serving whichever model artefacts exist.

Backend resolution order:
1. Fine-tuned transformer checkpoints under models/trained/run-*/ (uses the
   newest metadata.json when several runs exist).
2. The classical baseline artefact models/trained/baseline_model.joblib.

Every prediction reports its backend and model version so API responses and the
dashboard can never present a baseline prediction as a fine-tuned transformer
prediction (or vice versa).
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data.text_preprocessor import clean_text
from src.inference.confidence_score import confidence_warning, softmax_confidences
from src.utils import get_logger, load_yaml_config, project_path

logger = get_logger(__name__)

_SHARED: "SentimentPredictor | None" = None


class SentimentPredictor:
    """Clean input text and return sentiment plus confidence for one backend."""

    def __init__(self):
        self.cleaning_config = load_yaml_config("config.yaml")["cleaning"]
        self.labels: list[str] = ["negative", "neutral", "positive"]
        self.backend = "none"
        self.model_version = "unavailable"
        self._transformer = None
        self._tokenizer = None
        self._baseline = None
        self._load_backend()

    # ------------------------------------------------------------------ #
    # Backend loading
    # ------------------------------------------------------------------ #
    def _load_backend(self) -> None:
        trained_root = project_path("models/trained")
        transformer_dirs = sorted(
            (path for path in trained_root.glob("run-*") if (path / "metadata.json").exists()),
            key=lambda path: json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            .get("saved_at", ""),
        )
        if transformer_dirs:
            try:
                from src.models.model_loader import load_transformer_model

                model_dir = transformer_dirs[-1]
                self._transformer, self._tokenizer, metadata = load_transformer_model(model_dir)
                self.backend = "transformer"
                self.model_version = metadata.get("base_checkpoint", model_dir.name)
                self._metadata = metadata
                logger.info("Predictor using fine-tuned transformer %s", model_dir)
                return
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.error("Failed to load transformer backend: %s", exc)

        baseline_path = trained_root / "baseline_model.joblib"
        if baseline_path.exists():
            try:
                from src.models.baseline_model import BaselineSentimentModel

                self._baseline = BaselineSentimentModel.load(baseline_path)
                self.backend = "baseline"
                self.model_version = "tfidf-logreg-baseline"
                self._metadata = {"artefact": str(baseline_path)}
                logger.warning(
                    "Predictor using the BASELINE model (tfidf+logreg); no fine-tuned "
                    "transformer checkpoint is available yet"
                )
                return
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.error("Failed to load baseline backend: %s", exc)

        logger.error("No model artefacts found; predictions are unavailable")

    @property
    def ready(self) -> bool:
        """True when a usable backend is loaded."""
        return self.backend != "none"

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, text: str) -> dict:
        """Predict sentiment for one cleaned review and describe the result."""
        cleaned = clean_text(text or "", self.cleaning_config)
        if not cleaned:
            raise ValueError("Review text is empty after cleaning")

        if self._transformer is not None:
            sentiment, confidence = self._predict_transformer(cleaned)
        elif self._baseline is not None:
            sentiment, confidence = self._predict_baseline(cleaned)
        else:
            raise RuntimeError("No model backend available; run a training script first")

        return {
            "cleaned_text": cleaned,
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "low_confidence": confidence_warning(confidence),
            "backend": self.backend,
            "model_version": self.model_version,
        }

    def _predict_transformer(self, cleaned: str) -> tuple[str, float]:
        import torch

        inputs = self._tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
        self._transformer.eval()
        with torch.no_grad():
            logits = self._transformer(**inputs).logits[0].tolist()
        probabilities = softmax_confidences(logits)
        best_index = probabilities.index(max(probabilities))
        return self._transformer.config.id2label[best_index], probabilities[best_index]

    def _predict_baseline(self, cleaned: str) -> tuple[str, float]:
        confidences = self._baseline.predict_confidences([cleaned])[0]
        sentiment = max(confidences, key=confidences.get)
        return sentiment, confidences[sentiment]

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def describe(self) -> dict:
        """Backend metadata for GET /model/info and the dashboard page."""
        training_summary: dict = {}
        summary_path = project_path("reports/metrics/training_summary_baseline.json")
        if self.backend == "transformer":
            candidates = sorted(project_path("reports/metrics").glob("training_summary_distilbert.json"))
            if candidates:
                summary_path = candidates[-1]
        try:
            training_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            training_summary = {}

        return {
            "backend": self.backend,
            "model_version": self.model_version,
            "ready": self.ready,
            "labels": self.labels,
            "label_mapping": {"rating<=2": "negative", "rating==3": "neutral", "rating>=4": "positive"},
            "training_summary": training_summary,
        }


def get_shared_predictor() -> SentimentPredictor:
    """Return a process-wide predictor instance (loaded once)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = SentimentPredictor()
    return _SHARED
