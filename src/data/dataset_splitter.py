"""Stratified train/validation/test splitting implemented on pandas only.

A stratified split keeps the sentiment class proportions close to the full
dataset in every split, which matters because review datasets are usually
label-imbalanced. The split is deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class SplitResult:
    """Container for the three splits plus per-split class distributions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def class_distribution(self, label_column: str = "sentiment") -> dict[str, dict[str, int]]:
        """Return class counts per split for logging and data_summary.json."""
        return {
            name: split[label_column].value_counts().sort_index().to_dict()
            for name, split in (
                ("train", self.train),
                ("validation", self.validation),
                ("test", self.test),
            )
        }

    def to_dict(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }


def stratified_split(
    df: pd.DataFrame,
    label_column: str = "sentiment",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> SplitResult:
    """Split ``df`` into train/validation/test preserving class proportions.

    Args:
        df: cleaned review dataframe.
        label_column: column holding the sentiment label.
        train_fraction: share of rows assigned to training.
        validation_fraction: share assigned to validation; the remainder is test.
        seed: seed for the per-class shuffling.

    Raises:
        ValueError: when fractions are inconsistent or a class is too small
            to appear in every split.
    """
    if train_fraction <= 0 or validation_fraction < 0:
        raise ValueError("Fractions must be positive")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction must leave a test share")

    test_fraction = 1.0 - train_fraction - validation_fraction

    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for label, group in df.groupby(label_column, sort=True):
        shuffled = group.sample(frac=1.0, random_state=seed)
        rows = len(shuffled)
        train_rows = round(rows * train_fraction)
        validation_rows = round(rows * validation_fraction)
        if train_rows == 0 or (validation_rows == 0 and validation_fraction > 0):
            raise ValueError(
                f"Class '{label}' has {rows} rows, too few for the configured split sizes"
            )

        train_parts.append(shuffled.iloc[:train_rows])
        validation_parts.append(shuffled.iloc[train_rows : train_rows + validation_rows])
        test_parts.append(shuffled.iloc[train_rows + validation_rows :])

    split = SplitResult(
        train=pd.concat(train_parts).reset_index(drop=True),
        validation=pd.concat(validation_parts).reset_index(drop=True),
        test=pd.concat(test_parts).reset_index(drop=True),
    )
    logger.info(
        "Stratified split sizes: %s (test share implied: %.2f)",
        split.to_dict(),
        test_fraction,
    )
    return split
