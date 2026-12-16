"""Torch dataset that pairs tokenised reviews with integer sentiment labels."""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features.tokenizer import TokenizerService


class ReviewDataset(Dataset):
    """Dataset of (input_ids, attention_mask, label) tensors for one split."""

    def __init__(self, dataframe: pd.DataFrame, tokenizer_service: TokenizerService, label2id: dict):
        if "review_text" not in dataframe.columns or "sentiment" not in dataframe.columns:
            raise ValueError("ReviewDataset requires 'review_text' and 'sentiment' columns")

        self.texts = dataframe["review_text"].astype(str).tolist()
        self.labels = [label2id[label] for label in dataframe["sentiment"]]
        encoded = tokenizer_service.encode(self.texts)
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[index], dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }
