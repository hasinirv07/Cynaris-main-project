"""HuggingFace tokenizer wrapper shared by training and inference."""

from __future__ import annotations

from typing import Iterable

from transformers import AutoTokenizer


class TokenizerService:
    """Load a pretrained tokenizer and encode review texts consistently.

    The same service settings (max_length, truncation, padding) are used at
    training and inference time so token distributions cannot drift.
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = 128,
        truncation: bool = True,
        padding: str = "max_length",
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.truncation = truncation
        self.padding = padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(self, texts: Iterable[str]) -> dict:
        """Tokenise an iterable of raw review strings into model inputs."""
        return self.tokenizer(
            list(texts),
            truncation=self.truncation,
            padding=self.padding,
            max_length=self.max_length,
        )

    @property
    def vocab_size(self) -> int:
        """Expose tokenizer vocabulary size for model info reporting."""
        return self.tokenizer.vocab_size
