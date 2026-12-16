"""Classical baseline: TF-IDF features + logistic regression.

The baseline gives a reference score the transformer models must beat; it is
also the fallback predictor when transformer inference is unavailable.
"""

from __future__ import annotations

from pathlib import Path

from src.utils import get_logger

logger = get_logger(__name__)

try:  # scikit-learn is optional only for environments running transformer-only flows
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - dependency guard
    SKLEARN_AVAILABLE = False


class BaselineSentimentModel:
    """Fit, predict and persist a TF-IDF + logistic-regression classifier."""

    def __init__(self, labels: list[str]):
        if not SKLEARN_AVAILABLE:
            raise RuntimeError(
                "scikit-learn and joblib are required for the baseline model; "
                "install requirements.txt first"
            )
        self.labels = list(labels)
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> "BaselineSentimentModel":
        """Fit the pipeline on cleaned review texts and their labels."""
        logger.info("Fitting baseline on %d texts", len(texts))
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        """Return predicted sentiment labels."""
        return list(self.pipeline.predict(texts))

    def predict_confidences(self, texts: list[str]) -> list[dict[str, float]]:
        """Return per-class probability dictionaries for each text."""
        rows = self.pipeline.predict_proba(texts)
        return [dict(zip(self.labels, map(float, row))) for row in rows]

    def save(self, path: str | Path) -> Path:
        """Persist the fitted pipeline alongside its label list."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"labels": self.labels, "pipeline": self.pipeline}, target)
        logger.info("Saved baseline model to %s", target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BaselineSentimentModel":
        """Load a previously saved baseline model."""
        payload = joblib.load(Path(path))
        instance = cls.__new__(cls)
        instance.labels = payload["labels"]
        instance.pipeline = payload["pipeline"]
        return instance
