"""Dataset-level validation executed before any cleaning or splitting."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataset cannot be used by the pipeline at all."""


#: Columns whose absence downgrades to a warning instead of a fatal error,
#: because the loader can derive them (sentiment comes from ratings).
OPTIONAL_COLUMNS = {"sentiment"}



@dataclass
class ValidationReport:
    """Structured outcome of dataset validation."""

    rows_total: int = 0
    missing_required_columns: list[str] = field(default_factory=list)
    missing_review_text: int = 0
    duplicate_rows: int = 0
    missing_sentiment: int = 0
    invalid_sentiment_labels: list[str] = field(default_factory=list)
    invalid_sentiment_rows: int = 0
    rating_out_of_range: int = 0
    sentiment_available: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_fatal(self) -> bool:
        """A dataset is unusable when required columns are absent."""
        return bool(self.errors)

    def to_dict(self) -> dict:
        """Serialisable view used in reports/metrics/data_summary.json."""
        return {
            "rows_total": self.rows_total,
            "missing_required_columns": self.missing_required_columns,
            "missing_review_text": self.missing_review_text,
            "duplicate_rows": self.duplicate_rows,
            "missing_sentiment": self.missing_sentiment,
            "invalid_sentiment_labels": self.invalid_sentiment_labels,
            "invalid_sentiment_rows": self.invalid_sentiment_rows,
            "rating_out_of_range": self.rating_out_of_range,
            "sentiment_available": self.sentiment_available,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list[str],
    allowed_labels: list[str],
    rating_min: int,
    rating_max: int,
) -> ValidationReport:
    """Validate a review dataframe without mutating it.

    Fatal issues (missing required columns other than the derivable
    ``sentiment`` column) are collected in ``report.errors``; quality issues
    (duplicates, missing labels, a missing sentiment column) are warnings the
    cleaning and loading stages are expected to resolve.
    """
    report = ValidationReport(rows_total=len(df))

    normalised_columns = {str(col).strip().lower() for col in df.columns}
    report.missing_required_columns = [
        column for column in required_columns if column not in normalised_columns
    ]
    fatal_missing = [
        column
        for column in report.missing_required_columns
        if column not in OPTIONAL_COLUMNS
    ]
    if report.missing_required_columns:
        report.warnings.append(
            "Missing optional columns (derivable from rating): "
            + ", ".join(report.missing_required_columns)
        )
    if fatal_missing:
        report.errors.append(
            "Dataset is missing required columns: " + ", ".join(fatal_missing)
        )
        logger.error("Validation failed: %s", report.errors)
        return report

    review_text = df["review_text"]
    report.missing_review_text = int(review_text.isna().sum()) + int(
        (review_text.astype(str).str.strip() == "").sum()
    )
    if report.missing_review_text:
        report.warnings.append(
            f"{report.missing_review_text} rows have missing or empty review_text"
        )

    report.duplicate_rows = int(df.duplicated(subset=["review_text"]).sum())
    if report.duplicate_rows:
        report.warnings.append(f"{report.duplicate_rows} duplicate review_text rows")

    sentiment = df["sentiment"] if "sentiment" in df.columns else None
    if sentiment is None:
        report.warnings.append("sentiment column absent; labels will be derived from rating")
    else:
        report.missing_sentiment = int(sentiment.isna().sum())
        present = sentiment.dropna().astype(str).str.strip().str.lower()
        invalid = sorted(set(present) - set(allowed_labels))
        report.invalid_sentiment_labels = invalid
        report.invalid_sentiment_rows = int((~present.isin(allowed_labels)).sum())
        report.sentiment_available = report.invalid_sentiment_rows < len(present)
        if invalid:
            report.warnings.append(
                f"unexpected sentiment values: {', '.join(invalid)}; "
                "labels will be derived from rating instead"
            )
        if report.missing_sentiment:
            report.warnings.append(
                f"{report.missing_sentiment} rows have missing sentiment labels"
            )

    rating = df["rating"]
    numeric_rating = pd.to_numeric(rating, errors="coerce")
    report.rating_out_of_range = int(
        ((numeric_rating < rating_min) | (numeric_rating > rating_max) | numeric_rating.isna()).sum()
    )
    if report.rating_out_of_range:
        report.warnings.append(
            f"{report.rating_out_of_range} ratings are missing or outside "
            f"[{rating_min}, {rating_max}]"
        )

    logger.info("Validation finished for %s rows", report.rows_total)
    return report


def raise_for_errors(report: ValidationReport) -> None:
    """Raise ``DataValidationError`` when the report contains fatal errors."""
    if report.is_fatal:
        raise DataValidationError("; ".join(report.errors))
