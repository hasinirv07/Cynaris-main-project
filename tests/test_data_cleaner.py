"""Tests for src.data.data_cleaner."""

from __future__ import annotations

import pandas as pd

from src.data.data_cleaner import DataCleaner


def make_cleaner(config: dict) -> DataCleaner:
    return DataCleaner(config["cleaning"])


def test_cleaner_removes_duplicate_reviews(sample_reviews_df, project_config):
    cleaned, stats = make_cleaner(project_config).clean(sample_reviews_df)

    assert cleaned["review_text"].is_unique
    assert stats.duplicate_rows_removed == 1
    assert stats.rows_out == stats.rows_in - stats.rows_removed


def test_cleaner_drops_missing_review_text(sample_reviews_df, project_config):
    cleaned, stats = make_cleaner(project_config).clean(sample_reviews_df)

    assert cleaned["review_text"].notna().all()
    assert cleaned["review_text"].str.strip().ne("").all()
    assert stats.rows_missing_review_text == 1
    assert "R3" not in set(cleaned["review_id"])


def test_cleaner_applies_text_cleaning(sample_reviews_df, project_config):
    cleaned, _ = make_cleaner(project_config).clean(sample_reviews_df)

    url_row = cleaned[cleaned["review_id"] == "R4"].iloc[0]
    assert "https://" not in url_row["review_text"]
    assert "spam.example.com" not in url_row["review_text"]
    assert url_row["review_text"] == url_row["review_text"].strip()


def test_cleaner_keeps_label_consistency(sample_reviews_df, project_config):
    cleaned, _ = make_cleaner(project_config).clean(sample_reviews_df)

    assert set(cleaned["sentiment"]).issubset({"positive", "negative", "neutral"})
    assert cleaned["rating"].between(1, 5).all()


def test_cleaner_does_not_mutate_input(sample_reviews_df, project_config):
    original = sample_reviews_df.copy()
    make_cleaner(project_config).clean(sample_reviews_df)

    pd.testing.assert_frame_equal(sample_reviews_df, original)


def test_cleaner_removes_overly_short_reviews(project_config):
    cleaner = DataCleaner(project_config["cleaning"])
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R2"],
            "review_text": ["ok", "Works exactly as described, happy with it"],
            "sentiment": ["neutral", "positive"],
            "rating": [3, 5],
        }
    )
    cleaned, stats = cleaner.clean(df)

    assert list(cleaned["review_id"]) == ["R2"]
    assert stats.too_short_reviews_removed == 1
