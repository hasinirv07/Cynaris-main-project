"""Batch prediction over lists of review texts."""

from __future__ import annotations

from src.inference.predictor import SentimentPredictor
from src.utils import get_logger

logger = get_logger(__name__)


class BatchPredictor:
    """Predict many reviews with per-item error isolation."""

    def __init__(self, predictor: SentimentPredictor | None = None):
        from src.inference.predictor import get_shared_predictor

        self.predictor = predictor or get_shared_predictor()

    def predict(self, texts: list[str]) -> dict:
        """Return per-item predictions plus aggregate sentiment counts.

        Invalid items are reported with an error message instead of aborting the
        whole batch.
        """
        results: list[dict] = []
        for index, text in enumerate(texts):
            try:
                prediction = self.predictor.predict(text)
                results.append(
                    {
                        "index": index,
                        "review_text": text,
                        "sentiment": prediction["sentiment"],
                        "confidence": prediction["confidence"],
                        "low_confidence": prediction["low_confidence"],
                    }
                )
            except ValueError:
                results.append({"index": index, "review_text": text, "error": "empty review text"})
            except Exception as exc:  # pragma: no cover - backend dependent
                logger.exception("Batch prediction failed at index %d", index)
                results.append({"index": index, "review_text": text, "error": str(exc)})

        counts: dict[str, int] = {}
        for item in results:
            if "sentiment" in item:
                counts[item["sentiment"]] = counts.get(item["sentiment"], 0) + 1

        return {"results": results, "sentiment_counts": counts, "total": len(results)}
