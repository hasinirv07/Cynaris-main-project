# Model Documentation

## Options

| Choice | Checkpoint | Role |
| --- | --- | --- |
| `distilbert` (default) | `distilbert-base-uncased` | Primary fine-tuned model; cheaper to train and serve |
| `bert` | `bert-base-uncased` | Heavier comparison option selected via CLI/config |
| `baseline` | TF-IDF (1-2 grams) + logistic regression | Classical reference the transformers must beat |

Label space: `negative` (id 0), `neutral` (id 1), `positive` (id 2). Labels come from dataset
`sentiment` values when usable, otherwise from the documented rating mapping (<=2 negative,
==3 neutral, >=4 positive).

## Module map

- `src/features/tokenizer.py` — `TokenizerService` wraps `AutoTokenizer`; identical max_length /
  truncation / padding settings at training and inference time.
- `src/features/text_encoder.py` — `ReviewDataset` builds (input_ids, attention_mask, labels)
  tensors from a cleaned split dataframe.
- `src/models/model_factory.py` — resolves a CLI choice to a checkpoint and constructs
  `AutoModelForSequenceClassification` with id2label/label2id metadata.
- `src/models/distilbert_classifier.py`, `bert_classifier.py` — thin builders for the two
  transformer options.
- `src/models/baseline_model.py` — sklearn pipeline with joblib persistence and per-class
  probability confidences.
- `src/models/model_loader.py` — saves/loads fine-tuned checkpoints with tokenizer plus
  `metadata.json` (base checkpoint, label maps, dataset source, hyperparameters, test metrics).
- `src/training/training_config.py` — hyperparameters from `config/model_config.yaml`.
- `src/training/trainer.py` — `TrainingPipeline` using HuggingFace Trainer: per-epoch evaluation,
  macro-F1 best-model selection, early stopping, checkpoint pruning, validation/test metric
  computation, and version-adaptive TrainingArguments construction (unsupported options are
  dropped with a warning rather than crashing on transformers releases that renamed them).
- `src/training/callbacks.py` — early stopping plus JSONL epoch/metric logging for curves.
- `src/training/checkpoint_manager.py` — timestamped checkpoint and final-model directories.

## Training procedure

1. `python scripts/prepare_dataset.py` produces the stratified splits.
2. `python scripts/train_model.py --model distilbert` (or `--model bert` / `--model baseline`).
3. The pipeline seeds all RNGs, tokenises the splits, loads the pretrained checkpoint with a fresh
   classification head, fine-tunes with the configured batch size / learning rate / epochs, applies
   early stopping with the configured patience, selects the best checkpoint by validation macro-F1,
   and saves the final model plus metadata.
4. Summaries land in `reports/metrics/training_summary_<model>.json`; epoch logs in the run's
   checkpoint directory as `training_log.jsonl`.

## Current state (do not overstate)

- Verified trained artefact: `models/trained/baseline_model.joblib` with
  `reports/metrics/training_summary_baseline.json` (synthetic-sample data).
- Transformer fine-tuning code is implemented and unit-tested, but a complete DistilBERT training
  run has not finished yet, so no transformer weights or metrics exist. See
  DEVELOPMENT_PROGRESS.md for the pending verification step.
- All recorded metrics come from the SYNTHETIC sample dataset (`source=synthetic` rows) and must
  never be presented as real-world performance.
