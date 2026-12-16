"""Training configuration dataclass built from config/model_config.yaml."""

from __future__ import annotations

from dataclasses import dataclass

from src.utils import load_yaml_config


@dataclass
class TrainingConfig:
    """All hyperparameters needed to fine-tune a sequence classifier."""

    model_choice: str
    model_name: str
    num_labels: int
    label2id: dict
    id2label: dict
    max_length: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    epochs: int
    weight_decay: float
    warmup_ratio: float
    early_stopping_patience: int
    seed: int
    models_trained_dir: str
    checkpoints_dir: str

    @classmethod
    def from_yaml(cls, model_choice: str = "distilbert", config: dict | None = None) -> "TrainingConfig":
        """Build a TrainingConfig, pulling model details from model_config.yaml."""
        root = config or load_yaml_config("config.yaml")
        model_config = load_yaml_config("model_config.yaml")

        from src.models.model_factory import resolve_model_name  # local import avoids a cycle

        model_block = model_config["model"]
        tokenizer_block = model_config["tokenizer"]
        training_block = model_config["training"]

        return cls(
            model_choice=model_choice,
            model_name=resolve_model_name(model_choice),
            num_labels=model_block["num_labels"],
            label2id=model_block["label2id"],
            id2label=model_block["id2label"],
            max_length=tokenizer_block["max_length"],
            batch_size=training_block["batch_size"],
            eval_batch_size=training_block["eval_batch_size"],
            learning_rate=training_block["learning_rate"],
            epochs=training_block["epochs"],
            weight_decay=training_block["weight_decay"],
            warmup_ratio=training_block["warmup_ratio"],
            early_stopping_patience=training_block["early_stopping_patience"],
            seed=root["reproducibility"]["seed"],
            models_trained_dir=root["paths"]["models_trained"],
            checkpoints_dir=root["paths"]["model_checkpoints"],
        )
