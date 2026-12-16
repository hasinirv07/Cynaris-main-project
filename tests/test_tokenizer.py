"""Tests for src.features.tokenizer and text_encoder (transformer-dependent)."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("transformers")

from src.features import ReviewDataset, TokenizerService  # noqa: E402

MODEL_NAME = "distilbert-base-uncased"
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}


@pytest.fixture(scope="module")
def tokenizer_service():
    return TokenizerService(model_name=MODEL_NAME, max_length=32)


def test_tokenizer_encodes_to_expected_shapes(tokenizer_service):
    encoded = tokenizer_service.encode(["great product", "poor item"])
    assert len(encoded["input_ids"]) == 2
    assert all(len(ids) == 32 for ids in encoded["input_ids"])
    assert tokenizer_service.vocab_size > 0


def test_tokenizer_truncates_long_reviews(tokenizer_service):
    long_text = "word " * 200
    encoded = tokenizer_service.encode([long_text])
    assert len(encoded["input_ids"][0]) == 32


def test_review_dataset_returns_tensor_items(tokenizer_service):
    df = pd.DataFrame(
        {
            "review_text": ["great item", "bad item", "okay item"],
            "sentiment": ["positive", "negative", "neutral"],
        }
    )
    dataset = ReviewDataset(df, tokenizer_service, LABEL2ID)
    assert len(dataset) == 3
    item = dataset[0]
    assert set(item) == {"input_ids", "attention_mask", "labels"}
    assert item["input_ids"].shape[-1] == 32
    assert item["labels"].item() == 2  # positive maps to id 2


def test_review_dataset_rejects_missing_columns(tokenizer_service):
    df = pd.DataFrame({"review_text": ["great item"]})
    with pytest.raises(ValueError):
        ReviewDataset(df, tokenizer_service, LABEL2ID)
