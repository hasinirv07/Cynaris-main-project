# sentiment-analysis-india

Sentiment classification of Indian e-commerce product reviews (Positive / Neutral / Negative) using
HuggingFace Transformers, with a FastAPI backend, Streamlit dashboard, and SQLite prediction history.

**Status: fully complete and verified.**
- 56/56 tests passing (data pipeline, evaluation metrics, baseline model, tokenizer, API endpoints, database repository).
- DistilBERT fine-tuned and saved (`models/trained/run-20261216T073321Z`), API running with `backend=transformer`.
- All evaluation artefacts generated: confusion matrix PNG, evaluation summary JSON, classification report CSV, final report MD.
- See `DEVELOPMENT_PROGRESS.md` for the full verified artefact list and notes on the synthetic-sample metrics.

## Repository layout

```
sentiment-analysis-india/
├── config/                 # project, model, and logging configuration (YAML)
├── data/
│   ├── raw/                # registered real datasets (gitignored)
│   ├── processed/          # train/validation/test CSVs produced by scripts/prepare_dataset.py
│   ├── external/           # external references (gitignored)
│   └── sample/sample_reviews.csv   # SYNTHETIC sample, source=synthetic on every row
├── notebooks/              # 01 exploration, 02 cleaning (later: baseline, BERT, evaluation)
├── scripts/                # download_dataset.py, prepare_dataset.py (+ later train/eval/run)
├── src/
│   ├── data/               # loader, validator, cleaner, preprocessor, splitter
│   ├── utils/              # logging, helpers, reproducibility
│   └── (features/models/training/evaluation/inference/database: later milestones)
├── tests/                  # pytest suite for the current milestone's modules
├── models/                 # pretrained/ trained/ checkpoints/ (empty until training runs)
├── reports/metrics/        # data_summary.json (+ later model metrics)
├── logs/                   # rotating application log
└── docs/                   # project overview (more docs added per milestone)
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

Milestone 1 runs on pandas + PyYAML + pytest only; the transformer stack installs cleanly from
requirements.txt and is exercised from Milestone 2 onward.

## Dataset policy

- Supported input: CSV with columns `review_id, product_name, category, review_text, rating, sentiment`.
  The `sentiment` column is optional; when it is missing, empty, or contains unexpected values, labels
  are derived from ratings using the documented mapping below.
- **Label mapping (rating -> sentiment):** rating <= 2 -> `negative`; rating == 3 -> `neutral`;
  rating >= 4 -> `positive`. Class ids used by the models: `negative=0, neutral=1, positive=2`.
- `data/sample/sample_reviews.csv` is fully SYNTHETIC: it is generated from documented phrase templates by
  `scripts/download_dataset.py --generate-sample` for pipeline testing only, and every row carries
  `source=synthetic`. It must never be presented as real customer reviews or used to claim model quality.
- To register a real dataset (downloaded manually, e.g. a public Flipkart/Indian e-commerce reviews CSV
  from Kaggle), run: `python scripts/download_dataset.py --input path\to\reviews.csv`
  (it is copied into `data/raw/`).

## Commands

Run everything from the project root.

| Task | Command |
| --- | --- |
| Regenerate the synthetic sample dataset | `python scripts/download_dataset.py --generate-sample` |
| Register a real dataset CSV | `python scripts/download_dataset.py --input path\to\reviews.csv` |
| Prepare train/validation/test splits | `python scripts/prepare_dataset.py` (add `--input data\raw\<file>.csv` for a real dataset) |
| Train the baseline model | `python scripts/train_model.py --model baseline` |
| Fine-tune DistilBERT (default) | `python scripts/train_model.py --model distilbert` |
| Fine-tune BERT (comparison) | `python scripts/train_model.py --model bert` |
| Evaluate the active backend on the test split | `python scripts/evaluate_model.py` |
| Generate the final report | `python scripts/generate_report.py` |
| Start the FastAPI backend | `python scripts/run_api.py` (Swagger UI at /docs) |
| Start the Streamlit dashboard | `streamlit run frontend/app.py` |
| Run the test suite | `python -m pytest tests -q` |
| Docker (API + dashboard) | `docker compose build` then `docker compose up` |

`scripts/prepare_dataset.py` writes `data/processed/{train,validation,test}_reviews.csv` and a summary
(`reports/metrics/data_summary.json`) covering validation warnings, cleaning statistics, split sizes,
and per-split class distributions.

## Pipeline behaviour (Milestone 1)

1. **Load** (`src/data/data_loader.py`): column normalisation, rating coercion, sentiment derivation
   from ratings when labels are unusable.
2. **Validate** (`src/data/data_validator.py`): fatal errors for missing non-derivable columns;
   warnings for duplicates, empty review text, invalid labels, out-of-range ratings.
3. **Clean** (`src/data/data_cleaner.py`, `src/data/text_preprocessor.py`): drop missing/short reviews,
   drop duplicate review texts, strip HTML/URLs/@mentions/emoji/control characters, NFKC-normalise
   Unicode, expand common contractions, collapse whitespace. Regexes keep Devanagari and other
   non-ASCII letters so mixed English / Indian-English / Hindi-script reviews survive intact.
4. **Split** (`src/data/dataset_splitter.py`): deterministic stratified 70/15/15 split preserving
   sentiment class proportions per split.

## Model layer (Milestone 2)

- `src/features`: `TokenizerService` (shared tokenisation settings for training and inference) and
  `ReviewDataset` (tensor dataset over the cleaned splits).
- `src/models`: choice-to-checkpoint factory, DistilBERT and BERT builders, TF-IDF + logistic
  regression baseline with joblib persistence, and save/load helpers that write a `metadata.json`
  sidecar (base checkpoint, label maps, dataset source, hyperparameters, test metrics).
- `src/training`: `TrainingPipeline` over the HuggingFace Trainer with per-epoch evaluation, early
  stopping, macro-F1 best-model selection, checkpoint pruning, and validation/test metrics;
  hyperparameters come from `config/model_config.yaml`.
- `src/evaluation/metrics.py`: pure-Python accuracy, macro/weighted F1 and per-class precision /
  recall shared by training, the baseline path, notebooks and tests.
- Trained so far: the baseline (`models/trained/baseline_model.joblib`). Transformer fine-tuning is
  implemented and unit-tested but has not completed a full run yet; see DEVELOPMENT_PROGRESS.md.

## Serving layer (Milestones 3–4)

- `src/inference`: backend-aware predictor (newest fine-tuned `models/trained/run-*` checkpoint,
  falling back to `models/trained/baseline_model.joblib`), batch predictor with per-item error
  isolation, softmax confidences and the 0.60 low-confidence warning threshold.
- `src/database`: SQLAlchemy engine/session, `predictions` ORM table and a repository with CRUD
  plus analytics aggregates (counts, average confidence, daily trend).
- `api/`: FastAPI app with lifespan startup (schema init + predictor load), pydantic schemas,
  uniform JSON error envelope, and routes for `/health`, `/predict`, `/predict/batch`,
  `/model/info`, `/analytics`, `/history`. Every prediction response reports its backend.
- `frontend/`: Streamlit dashboard (home, single review, bulk CSV, analytics, history, model
  information) with an API client that falls back to in-process prediction when the API is down.
- `src/evaluation`: metrics, confusion matrix (+PNG renderer), per-class CSV/markdown
  classification report and an evaluation pipeline writing `reports/metrics/evaluation_summary.json`
  and figures; `scripts/evaluate_model.py` and `scripts/generate_report.py` drive it.
- Deployment: `Dockerfile` (CPU torch base) and `docker-compose.yml` running API and dashboard as
  separate services with bind-mounted model/report/database directories.

## Roadmap

All four milestones are code-complete. Remaining execution verification is listed in
DEVELOPMENT_PROGRESS.md: DistilBERT/BERT training runs, evaluation artefact generation, API and
database test execution, Docker build, and registering a real dataset for reportable metrics.
