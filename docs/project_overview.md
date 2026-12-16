# Project Overview

## Objective

Classify Indian e-commerce product reviews as Positive, Neutral, or Negative using a fine-tuned
HuggingFace transformer (DistilBERT by default, BERT as an alternative), then serve predictions
through a FastAPI REST API with a Streamlit dashboard and SQLite prediction history.

## Architecture (target state)

```
CSV dataset -> data pipeline (src/data) -> tokenisation (src/features)
            -> model training (src/models, src/training) -> evaluation (src/evaluation)
            -> inference (src/inference) -> FastAPI API (api/) + SQLite (src/database)
            -> Streamlit dashboard (frontend/)
```

Currently implemented: the data pipeline stage, configuration, logging, and tests for those
modules. The model, training, evaluation, inference, database, API, and frontend stages are
planned for Milestones 2–4 and are not implemented yet.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `src/data/data_loader.py` | Read CSV datasets, normalise columns, derive sentiment labels from ratings when labels are unusable |
| `src/data/data_validator.py` | Classify dataset problems as fatal errors (missing required columns) or warnings (duplicates, missing text, bad labels, bad ratings) |
| `src/data/data_cleaner.py` | Dataset-level cleaning: drop missing/short reviews and duplicate review texts; report statistics |
| `src/data/text_preprocessor.py` | Per-review cleaning: NFKC Unicode, HTML/URL/@mention/emoji removal, contraction expansion, whitespace collapse; preserves Devanagari and Hinglish |
| `src/data/dataset_splitter.py` | Deterministic stratified 70/15/15 train/validation/test split in pandas |
| `src/utils/logger.py` | Single central logging configuration (console + rotating file) |
| `src/utils/helpers.py` | Project-root path resolution, YAML/JSON IO, timestamps |
| `src/utils/reproducibility.py` | Seed Python/NumPy/PyTorch RNGs |
| `scripts/download_dataset.py` | Register real dataset CSVs; generate the clearly-labelled synthetic sample |
| `scripts/prepare_dataset.py` | Orchestrate load -> validate -> clean -> split -> save plus data_summary.json |

## Label mapping

Ratings are the ground truth for labels when sentiment labels are absent: rating <= 2 -> negative,
rating == 3 -> neutral, rating >= 4 -> positive. Model class ids: negative=0, neutral=1, positive=2.

## Data provenance

The only dataset currently in the repository is `data/sample/sample_reviews.csv`, generated from
documented phrase templates and marked `source=synthetic` on every row. It exists to exercise the
pipeline and tests. Real datasets must be supplied by the user via
`scripts/download_dataset.py --input <csv>`; the project never presents synthetic rows as real
customer reviews.
