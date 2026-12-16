"""CSV loading and label derivation for review datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.data_validator import (
    DataValidationError,
    ValidationReport,
    raise_for_errors,
    validate_dataframe,
)
from src.utils import get_logger, project_path
from src.utils.reproducibility import set_seed

logger = get_logger(__name__)


class ReviewDataLoader:
    """Load raw review CSVs, normalise their columns and derive sentiment labels.

    Sentiment labels are derived from ratings only when the sentiment column
    is absent, empty, or contains values outside the allowed label set.
    """

    def __init__(self, config: dict, seed: int = 42):
        self.config = config
        self.seed = seed
        data_cfg = config["data"]
        self.required_columns: list[str] = data_cfg["required_columns"]
        self.allowed_labels: list[str] = data_cfg["allowed_labels"]
        self.rating_min: int = data_cfg["rating_min"]
        self.rating_max: int = data_cfg["rating_max"]
        mapping = data_cfg["rating_to_sentiment"]
        self._negative_max = mapping["negative_max"]
        self._neutral_rating = mapping["neutral_rating"]
        self._positive_min = mapping["positive_min"]

    # ------------------------------------------------------------------ #
    # Label derivation
    # ------------------------------------------------------------------ #
    def sentiment_from_rating(self, rating: float) -> str:
        """Map a numeric star rating to a sentiment label.

        Mapping (documented in README.md):
            rating <= 2  -> negative
            rating == 3  -> neutral
            rating >= 4  -> positive
        """
        if pd.isna(rating):
            raise ValueError("Cannot derive sentiment from a missing rating")
        if rating <= self._negative_max:
            return "negative"
        if rating >= self._positive_min:
            return "positive"
        if rating == self._neutral_rating:
            return "neutral"
        raise ValueError(f"Rating {rating!r} outside supported range")

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load_csv(self, path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
        """Read, normalise, validate and (if needed) relabel a review CSV.

        Returns:
            A tuple of the prepared dataframe and its validation report.

        Raises:
            FileNotFoundError: when ``path`` does not exist.
            DataValidationError: when required columns are missing.
        """
        resolved = project_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset file not found: {resolved}")

        logger.info("Loading dataset from %s", resolved)
        try:
            df = pd.read_csv(resolved)
        except pd.errors.ParserError as exc:  # pragma: no cover - malformed input
            logger.exception("Failed to parse CSV %s", resolved)
            raise DataValidationError(f"Could not parse CSV: {exc}") from exc

        df = self._normalise_columns(df)
        report = validate_dataframe(
            df,
            required_columns=self.required_columns,
            allowed_labels=self.allowed_labels,
            rating_min=self.rating_min,
            rating_max=self.rating_max,
        )
        raise_for_errors(report)

        df = df.dropna(subset=["rating"]).reset_index(drop=True)
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        df = df.dropna(subset=["rating"]).reset_index(drop=True)

        if report.sentiment_available and "sentiment" in df.columns:
            labelled = df["sentiment"].astype(str).str.strip().str.lower()
            if not labelled.isin(self.allowed_labels).all():
                df["sentiment"] = self._derive_labels(df)
        else:
            df["sentiment"] = self._derive_labels(df)

        df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
        set_seed(self.seed)
        logger.info("Loaded %d usable rows from %s", len(df), resolved.name)
        return df, report

    def load_sample(self) -> tuple[pd.DataFrame, ValidationReport]:
        """Load the clearly-labelled synthetic sample dataset."""
        return self.load_csv(self.config["paths"]["sample_data"])

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _normalise_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace from column names and make them lowercase."""
        df = df.copy()
        df.columns = [str(column).strip().lower() for column in df.columns]
        return df

    def _derive_labels(self, df: pd.DataFrame) -> pd.Series:
        """Derive sentiment labels from the rating column."""
        logger.warning("Deriving sentiment labels from ratings (documented mapping)")
        return df["rating"].map(self.sentiment_from_rating)
