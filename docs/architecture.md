# Architecture

## Pipeline

```
CSV dataset
  -> src/data (load, validate, clean, preprocess, stratified split)
  -> src/features (tokenisation, tensor dataset)
  -> src/models + src/training (DistilBERT/BERT fine-tuning, baseline, checkpoints)
  -> src/evaluation (metrics, confusion matrix, classification report, figures)
  -> src/inference (predictor, batch predictor, confidence warnings)
  -> api/ (FastAPI REST) + src/database (SQLite history)
  -> frontend/ (Streamlit dashboard) and Docker deployment
```

## Layers and responsibilities

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Configuration | `config/*.yaml`, `.env` | paths, cleaning flags, split fractions, model/training hyperparameters, logging |
| Data | `src/data` | loading with documented rating-to-label derivation, validation (fatal vs warning), cleaning, Unicode-safe preprocessing, stratified splitting |
| Features | `src/features` | shared tokenisation settings; torch Dataset production |
| Models | `src/models` | checkpoint resolution, DistilBERT/BERT construction, classical baseline, artefact save/load with metadata sidecars |
| Training | `src/training` | HuggingFace Trainer pipeline, early stopping, JSONL epoch logging, checkpoint pruning |
| Evaluation | `src/evaluation` | pure-Python metrics, confusion matrix (+PNG), per-class CSV/markdown reports, pipeline writing artefacts |
| Inference | `src/inference` | backend resolution (fine-tuned transformer else baseline), single/batch prediction, softmax confidences, low-confidence warnings |
| Persistence | `src/database` | SQLAlchemy engine/session, `predictions` ORM table, repository CRUD and analytics queries |
| Interface | `api/`, `frontend/` | FastAPI routes with pydantic schemas and uniform error JSON; Streamlit pages with API client and local fallback |
| Operations | `scripts/`, Dockerfile, docker-compose.yml | reproducible entrypoints for every phase and containerised backend/frontend services |

## Key design decisions

- **Backend provenance everywhere.** Predictor responses, API payloads and dashboard cards carry
  `backend` and `model_version`; a baseline prediction is never presented as a fine-tuned
  transformer prediction.
- **Dataset honesty.** The only shipped dataset is synthetic (`source=synthetic` rows). Every
  summary/report records `dataset_source` and the final report restates it.
- **Pure-Python metrics** shared by trainer, baseline path, evaluation and tests so metric
  definitions cannot drift between stages.
- **Version-adaptive Trainer wiring** because transformers renames TrainingArguments options
  between releases; unsupported options are dropped with logged warnings.
- **Graceful degradation:** the API starts without a model (503 on /predict with a clear error),
  and dashboard pages fall back to in-process prediction when the API is down; history/analytics
  pages explain that they need the backend.
