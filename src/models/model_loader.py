"""Saving and loading fine-tuned transformer models with metadata."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils import get_logger, utc_timestamp

logger = get_logger(__name__)


def save_transformer_model(
    model,
    tokenizer_service,
    output_dir: str | Path,
    metadata: dict,
) -> Path:
    """Persist model weights, tokenizer and a metadata.json sidecar file."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    tokenizer_service.tokenizer.save_pretrained(target)

    metadata = dict(metadata)
    metadata["saved_at"] = utc_timestamp()
    metadata["model_class"] = model.__class__.__name__
    with (target / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    logger.info("Saved fine-tuned model, tokenizer and metadata to %s", target)
    return target


def load_transformer_model(model_dir: str | Path):
    """Load a fine-tuned checkpoint directory.

    Returns:
        Tuple of (model, tokenizer, metadata dict).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = Path(model_dir)
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    model = AutoModelForSequenceClassification.from_pretrained(directory)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    logger.info("Loaded fine-tuned model from %s", directory)
    return model, tokenizer, metadata
