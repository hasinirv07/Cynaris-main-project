"""Factory resolving model identifiers and building sequence classifiers."""

from __future__ import annotations

from src.utils import get_logger, load_yaml_config

logger = get_logger(__name__)

#: Supported model choices exposed on the CLI / API.
MODEL_CHOICES = ("distilbert", "bert")


def resolve_model_name(choice: str = "distilbert") -> str:
    """Map a short model choice to its HuggingFace checkpoint identifier.

    DistilBERT is the default because it is considerably cheaper to fine-tune
    than full BERT while keeping competitive accuracy on review sentiment.
    """
    model_config = load_yaml_config("model_config.yaml")["model"]
    choice = (choice or model_config["default_name"]).lower()
    if choice == "distilbert":
        name = model_config["default_name"]
    elif choice == "bert":
        name = model_config["alternatives"]["bert"]
    else:
        raise ValueError(f"Unknown model choice {choice!r}; expected one of {MODEL_CHOICES}")
    logger.info("Resolved model choice '%s' to checkpoint '%s'", choice, name)
    return name


def create_sequence_classifier(
    model_name: str,
    num_labels: int,
    id2label: dict,
    label2id: dict,
):
    """Load a pretrained checkpoint with a fresh classification head."""
    from transformers import AutoModelForSequenceClassification

    logger.info("Loading pretrained checkpoint %s (%d labels)", model_name, num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={int(k): v for k, v in id2label.items()},
        label2id=label2id,
    )
    return model
