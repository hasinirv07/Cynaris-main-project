"""BERT sequence classifier builder (heavier alternative to DistilBERT)."""

from __future__ import annotations

from src.models.model_factory import create_sequence_classifier, resolve_model_name


def build_bert_classifier(model_config: dict):
    """Return a BERT model configured for three-way sentiment output."""
    model = model_config["model"]
    return create_sequence_classifier(
        resolve_model_name("bert"),
        num_labels=model["num_labels"],
        id2label=model["id2label"],
        label2id=model["label2id"],
    )
