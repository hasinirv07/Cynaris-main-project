"""Tests for src.data.dataset_splitter."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.dataset_splitter import stratified_split


def make_dataframe() -> pd.DataFrame:
    rows = []
    for sentiment, count in (("negative", 40), ("neutral", 40), ("positive", 40)):
        rows.extend(
            {
                "review_id": f"{sentiment[0].upper()}{index}",
                "review_text": f"{sentiment} review number {index}",
                "sentiment": sentiment,
            }
            for index in range(count)
        )
    return pd.DataFrame(rows)


def test_split_sizes_match_configured_fractions(project_config):
    cfg = project_config["splitting"]
    df = make_dataframe()
    split = stratified_split(
        df,
        train_fraction=cfg["train_fraction"],
        validation_fraction=cfg["validation_fraction"],
        seed=project_config["reproducibility"]["seed"],
    )

    sizes = split.to_dict()
    total = sum(sizes.values())
    assert total == len(df)
    assert abs(sizes["train"] / total - cfg["train_fraction"]) < 0.02
    assert abs(sizes["validation"] / total - cfg["validation_fraction"]) < 0.02
    assert sizes["test"] > 0


def test_split_is_stratified(project_config):
    cfg = project_config["splitting"]
    df = make_dataframe()
    split = stratified_split(
        df,
        train_fraction=cfg["train_fraction"],
        validation_fraction=cfg["validation_fraction"],
        seed=project_config["reproducibility"]["seed"],
    )

    distribution = split.class_distribution()
    for split_name, counts in distribution.items():
        assert set(counts) == {"negative", "neutral", "positive"}, split_name


def test_split_is_deterministic(project_config):
    cfg = project_config["splitting"]
    seed = project_config["reproducibility"]["seed"]
    df = make_dataframe()
    fractions = _fractions(cfg)
    first = stratified_split(df, seed=seed, **fractions)
    second = stratified_split(df, seed=seed, **fractions)

    pd.testing.assert_frame_equal(first.train, second.train)
    pd.testing.assert_frame_equal(first.test, second.test)


def test_split_raises_for_impossible_fractions():
    df = make_dataframe()
    with pytest.raises(ValueError):
        stratified_split(df, train_fraction=0.9, validation_fraction=0.2)
    with pytest.raises(ValueError):
        stratified_split(df, train_fraction=0.0, validation_fraction=0.1)


def test_split_raises_for_tiny_classes():
    df = pd.DataFrame(
        {
            "review_id": ["R1", "R2", "R3"],
            "review_text": ["a", "b", "c"],
            "sentiment": ["negative", "neutral", "positive"],
        }
    )
    with pytest.raises(ValueError):
        stratified_split(df, train_fraction=0.7, validation_fraction=0.15)


def _fractions(cfg: dict) -> dict:
    return {
        "train_fraction": cfg["train_fraction"],
        "validation_fraction": cfg["validation_fraction"],
    }
