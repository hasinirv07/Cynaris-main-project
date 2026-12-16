"""Shared pytest fixtures for the data pipeline tests."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.utils import load_yaml_config  # noqa: E402


@pytest.fixture(scope="session")
def project_config() -> dict:
    """Project configuration loaded from config/config.yaml."""
    return load_yaml_config("config.yaml")


@pytest.fixture()
def sample_reviews_df() -> pd.DataFrame:
    """Small dirty review dataframe used by cleaning and loader tests."""
    return pd.DataFrame(
        {
            "review_id": ["R1", "R2", "R3", "R4", "R5"],
            "product_name": ["Product A", "Product B", "Product C", "Product D", "Product E"],
            "category": ["electronics", "clothing", "grocery", "home_appliances", "electronics"],
            "review_text": [
                "Great product, works well",
                "Great product, works well",          # duplicate of R1
                None,                                  # missing review text
                "  visit https://spam.example.com for deals  ",  # noisy but valid
                "Average product, okay okay",           # neutral
            ],
            "rating": [5, 5, 4, 2, 3],
            "sentiment": ["positive", "positive", "positive", "negative", "neutral"],
        }
    )
