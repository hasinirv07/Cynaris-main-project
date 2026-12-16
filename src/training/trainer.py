"""Fine-tuning pipeline built on the HuggingFace Trainer."""

from __future__ import annotations

import inspect

import pandas as pd

from src.evaluation.metrics import classification_metrics
from src.features import ReviewDataset, TokenizerService
from src.models import create_sequence_classifier
from src.models.model_loader import save_transformer_model
from src.training.callbacks import EpochLoggingCallback, build_early_stopping
from src.training.checkpoint_manager import CheckpointManager
from src.training.training_config import TrainingConfig
from src.utils import get_logger, load_yaml_config, save_json, utc_timestamp
from src.utils.reproducibility import set_seed

logger = get_logger(__name__)


def _instantiate_resilient(arguments_class, parameters: dict):
    """Instantiate TrainingArguments, dropping kwargs the installed version rejects.

    HuggingFace renames or removes TrainingArguments options between releases
    (for example warmup_ratio). Instead of pinning the project to one release,
    unknown/renamed options are removed one at a time and logged.
    """
    import re

    parameters = dict(parameters)
    while True:
        try:
            return arguments_class(**parameters)
        except TypeError as exc:
            match = re.search(r"unexpected keyword argument '([^']+)'", str(exc))
            if not match:
                raise
            dropped = match.group(1)
            logger.warning("Dropping unsupported TrainingArguments option '%s'", dropped)
            parameters.pop(dropped, None)


class TrainingPipeline:
    """Fine-tune a transformer classifier on the prepared review splits."""

    def __init__(self, config: TrainingConfig, dataset_source: str = "synthetic_sample"):
        self.config = config
        self.dataset_source = dataset_source
        self.tokenizer_service = TokenizerService(
            model_name=config.model_name,
            max_length=config.max_length,
        )
        self.checkpoints = CheckpointManager(
            checkpoints_dir=config.checkpoints_dir, trained_dir=config.models_trained_dir
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(
        self,
        train_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict:
        """Train, select the best checkpoint, persist the model and report metrics."""
        set_seed(self.config.seed)

        train_dataset = ReviewDataset(train_df, self.tokenizer_service, self.config.label2id)
        validation_dataset = ReviewDataset(
            validation_df, self.tokenizer_service, self.config.label2id
        )
        test_dataset = ReviewDataset(test_df, self.tokenizer_service, self.config.label2id)

        model = create_sequence_classifier(
            model_name=self.config.model_name,
            num_labels=self.config.num_labels,
            id2label=self.config.id2label,
            label2id=self.config.label2id,
        )

        from transformers import Trainer, TrainingArguments

        arguments = self._build_training_arguments(TrainingArguments)
        logging_callback = EpochLoggingCallback(
            self.checkpoints.checkpoint_dir / "training_log.jsonl"
        )

        trainer = Trainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            callbacks=[
                build_early_stopping(self.config.early_stopping_patience),
                logging_callback.callback,
            ],
            compute_metrics=self._compute_metrics,
        )

        logger.info("Starting fine-tuning of %s", self.config.model_name)
        trainer.train()

        validation_outputs = trainer.predict(validation_dataset)
        test_outputs = trainer.predict(test_dataset)

        metrics = {
            "validation": self._metrics_from_outputs(validation_outputs),
            "test": self._metrics_from_outputs(test_outputs),
        }

        model_dir = save_transformer_model(
            trainer.model,
            self.tokenizer_service,
            self.checkpoints.final_model_dir,
            metadata={
                "model_choice": self.config.model_choice,
                "base_checkpoint": self.config.model_name,
                "num_labels": self.config.num_labels,
                "label2id": self.config.label2id,
                "dataset_source": self.dataset_source,
                "trained_at": utc_timestamp(),
                "epochs_requested": self.config.epochs,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "test_metrics": metrics["test"],
            },
        )
        self.checkpoints.prune_checkpoints()

        summary = {
            "model_dir": str(model_dir),
            "checkpoint_dir": str(self.checkpoints.checkpoint_dir),
            "model_choice": self.config.model_choice,
            "base_checkpoint": self.config.model_name,
            "dataset_source": self.dataset_source,
            "dataset_sizes": {
                "train": len(train_dataset),
                "validation": len(validation_dataset),
                "test": len(test_dataset),
            },
            "metrics": metrics,
        }
        root_config = load_yaml_config("config.yaml")
        save_json(
            summary,
            project_path(root_config["paths"]["reports_metrics"])
            / f"training_summary_{self.config.model_choice}.json",
        )
        logger.info("Fine-tuning finished; summary written for %s", self.config.model_choice)
        return summary

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _build_training_arguments(self, arguments_class):
        """Build TrainingArguments across transformers API versions."""
        parameters = dict(
            output_dir=str(self.checkpoints.checkpoint_dir),
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.eval_batch_size,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=10,
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            save_total_limit=1,
            report_to=[],
            seed=self.config.seed,
        )
        signature = inspect.signature(arguments_class.__init__).parameters
        if "eval_strategy" in signature:
            parameters["eval_strategy"] = "epoch"
        else:  # pragma: no cover - older transformers versions
            parameters["evaluation_strategy"] = "epoch"
        if "use_cpu" in signature:
            parameters["use_cpu"] = self._force_cpu()
        else:  # pragma: no cover - older transformers versions
            parameters["no_cuda"] = self._force_cpu()
        if "warmup_steps" in signature:  # warmup_ratio is unavailable on some versions
            parameters.pop("warmup_ratio", None)
        return _instantiate_resilient(arguments_class, parameters)

    @staticmethod
    def _force_cpu() -> bool:
        """Use GPU when torch reports CUDA availability, otherwise CPU."""
        try:
            import torch

            return not torch.cuda.is_available()
        except Exception:  # pragma: no cover - torch guaranteed in Milestone 2
            return True

    def _compute_metrics(self, eval_pred):
        """Trainer hook converting logits to label strings and metric dicts."""
        import numpy as np

        logits = eval_pred.predictions
        label_ids = eval_pred.label_ids
        predictions = np.argmax(logits, axis=-1)
        id2label = {int(key): value for key, value in self.config.id2label.items()}
        y_true = [id2label[int(label)] for label in label_ids]
        y_pred = [id2label[int(label)] for label in predictions]
        metrics = classification_metrics(y_true, y_pred, ["negative", "neutral", "positive"])
        return {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        }

    def _metrics_from_outputs(self, outputs) -> dict:
        """Convert Trainer.predict outputs into the shared metric dictionary."""
        import numpy as np

        predictions = np.argmax(outputs.predictions, axis=-1)
        id2label = {int(key): value for key, value in self.config.id2label.items()}
        y_true = [id2label[int(label)] for label in outputs.label_ids]
        y_pred = [id2label[int(label)] for label in predictions]
        return classification_metrics(y_true, y_pred, ["negative", "neutral", "positive"])
