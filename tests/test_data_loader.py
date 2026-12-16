"""Tests for src.data.data_loader and src.data.data_validator."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.data_loader import ReviewDataLoader
from src.data.data_validator import DataValidationError, validate_dataframe


def make_loader(config: dict) -> ReviewDataLoader:
    return ReviewDataLoader(config, seed=config["reproducibility"]["seed"])


def test_sentiment_from_rating_mapping(project_config):
    loader = make_loader(project_config)
    assert loader.sentiment_from_rating(1) == "negative"
    assert loader.sentiment_from_rating(2) == "negative"
    assert loader.sentiment_from_rating(3) == "neutral"
    assert loader.sentiment_from_rating(4) == "positive"
    assert loader.sentiment_from_rating(5) == "positive"


def test_sentiment_from_rating_rejects_missing_rating(project_config):
    loader = make_loader(project_config)
    with pytest.raises(ValueError):
        loader.sentiment_from_rating(float("nan"))


def test_load_csv_derives_labels_when_sentiment_missing(tmp_path, project_config):
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R2", "R3"],
            "product_name": ["P1", "P2", "P3"],
            "category": ["electronics"] * 3,
            "review_text": ["great item", "poor item", "average item"],
            "rating": [5, 1, 3],
        }
    )
    csv_path = tmp_path / "reviews.csv"
    df.to_csv(csv_path, index=False)

    loaded, report = make_loader(project_config).load_csv(csv_path)

    assert list(loaded["sentiment"]) == ["positive", "negative", "neutral"]
    assert not report.sentiment_available
    assert any("sentiment" in warning for warning in report.warnings)


def test_load_csv_relabels_invalid_sentiment_values(tmp_path, project_config):
    df = pd.DataFrame(
        {
            "review_id": ["R1"],
            "product_name": ["P1"],
            "category": ["clothing"],
            "review_text": ["fine product"],
            "rating": [5],
            "sentiment": ["awsome"],  # invalid label
        }
    )
    csv_path = tmp_path / "reviews.csv"
    df.to_csv(csv_path, index=False)

    loaded, _ = make_loader(project_config).load_csv(csv_path)

    assert list(loaded["sentiment"]) == ["positive"]


def test_load_csv_raises_for_missing_required_columns(tmp_path, project_config):
    df = pd.DataFrame({"review_text": ["only text column"]})
    csv_path = tmp_path / "bad.csv"
    df.to_csv(csv_path, index=False)

    with pytest.raises(DataValidationError):
        make_loader(project_config).load_csv(csv_path)


def test_load_csv_raises_for_missing_file(project_config):
    with pytest.raises(FileNotFoundError):
        make_loader(project_config).load_csv("data/does/not/exist.csv")


def test_validate_dataframe_reports_duplicates_and_missing(project_config):
    data_cfg = project_config["data"]
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R2", "R3", "R4"],
            "product_name": ["P"] * 4,
            "category": ["c"] * 4,
            "review_text": ["same text", "same text", "", "another"],
            "rating": [5, 4, 3, 6],
            "sentiment": ["positive", "positive", None, "negative"],
        }
    )
    report = validate_dataframe(
        df,
        required_columns=data_cfg["required_columns"],
        allowed_labels=data_cfg["allowed_labels"],
        rating_min=data_cfg["rating_min"],
        rating_max=data_cfg["rating_max"],
    )

    assert report.duplicate_rows == 1
    assert report.missing_review_text == 1
    assert report.missing_sentiment == 1
    assert report.rating_out_of_range == 1
    assert report.is_fatal is False
