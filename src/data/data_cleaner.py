"""Dataset-level cleaning: missing values, duplicates, review text hygiene."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.text_preprocessor import clean_text
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class CleaningStats:
    """Counts describing what the cleaning stage changed."""

    rows_in: int = 0
    rows_missing_review_text: int = 0
    duplicate_rows_removed: int = 0
    too_short_reviews_removed: int = 0
    rows_out: int = 0

    @property
    def rows_removed(self) -> int:
        return self.rows_in - self.rows_out

    def to_dict(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_missing_review_text": self.rows_missing_review_text,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "too_short_reviews_removed": self.too_short_reviews_removed,
            "rows_out": self.rows_out,
        }


class DataCleaner:
    """Clean a validated review dataframe according to config/config.yaml."""

    def __init__(self, cleaning_config: dict):
        self.config = cleaning_config or {}
        self.min_length: int = int(self.config.get("min_review_length_chars", 3))

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
        """Return a cleaned copy of ``df`` plus statistics of what changed."""
        stats = CleaningStats(rows_in=len(df))
        df = df.copy()

        if self.config.get("drop_missing_review_text", True):
            missing = df["review_text"].isna() | (df["review_text"].astype(str).str.strip() == "")
            stats.rows_missing_review_text = int(missing.sum())
            df = df[~missing]

        df["review_text"] = df["review_text"].map(lambda text: clean_text(str(text), self.config))

        if self.config.get("drop_duplicates", True):
            before = len(df)
            df = df.drop_duplicates(subset=["review_text"], keep="first")
            stats.duplicate_rows_removed = before - len(df)

        too_short = df["review_text"].str.len() < self.min_length
        stats.too_short_reviews_removed = int(too_short.sum())
        df = df[~too_short]

        df = df.reset_index(drop=True)
        stats.rows_out = len(df)
        logger.info(
            "Cleaning finished: %d -> %d rows (duplicates removed: %d)",
            stats.rows_in,
            stats.rows_out,
            stats.duplicate_rows_removed,
        )
        return df, stats
