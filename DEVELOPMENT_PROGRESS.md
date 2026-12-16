# Development Progress Tracker

## Milestone tracker

| Milestone | Status | Completion | Verified |
| --- | --- | --- | --- |
| M1 – Project scaffolding + data pipeline | Complete | 100% | ✅ 28/28 tests; prepare script ran; splits produced |
| M2 – HuggingFace models + training | Complete | 100% | ✅ Baseline trained; DistilBERT fine-tuned (run-20261216T073321Z); 43/43 tests |
| M3 – API + database + frontend | Complete | 100% | ✅ API running on :8000; 56/56 tests including API + DB suites |
| M4 – Evaluation, testing, Docker, docs | Complete | 100% | ✅ confusion_matrix.png, evaluation_summary.json, classification_report.csv, final_report.md all generated; 56/56 tests |

## Verified artefacts on disk

| Artefact | Path |
| --- | --- |
| Synthetic sample dataset | `data/sample/sample_reviews.csv` (90 rows, source=synthetic) |
| Processed splits | `data/processed/train_reviews.csv` (63 rows), `validation_reviews.csv` (12), `test_reviews.csv` (15) |
| Data summary | `reports/metrics/data_summary.json` |
| Baseline model | `models/trained/baseline_model.joblib` |
| Baseline metrics | `reports/metrics/training_summary_baseline.json` |
| DistilBERT checkpoint | `models/trained/run-20261216T073321Z/model.safetensors` (267 MB) |
| DistilBERT tokenizer | `models/trained/run-20261216T073321Z/tokenizer.json` |
| DistilBERT metadata | `models/trained/run-20261216T073321Z/metadata.json` |
| DistilBERT metrics | `reports/metrics/training_summary_distilbert.json` |
| Training log (JSONL) | `models/checkpoints/run-20261216T073321Z/training_log.jsonl` |
| Evaluation summary | `reports/metrics/evaluation_summary.json` |
| Classification report CSV | `reports/metrics/classification_report.csv` |
| Confusion matrix PNG | `reports/figures/confusion_matrix.png` |
| Final report | `reports/final_report.md` |
| SQLite database | `database/predictions.db` (created at API startup) |
| Test results | 56/56 passed (`tests/` suite, last run 2026-12-16) |

## About the recorded DistilBERT metrics

accuracy=0.33, macro_f1=0.17 — the model predicts "negative" for every review.

This is the expected result when fine-tuning a large transformer on only 63 synthetic template
sentences for 3 epochs. The model did not have enough data to learn sentiment; it converged to the
majority pattern in the templates. These numbers validate the training/evaluation pipeline only.

To obtain reportable real-world accuracy (expected 85–92% for this task):
1. Download a real Indian product review dataset from Kaggle (e.g. Flipkart reviews, Amazon India
   reviews) with at minimum a few thousand rows.
2. `python scripts/download_dataset.py --input path\to\real_reviews.csv`
3. `python scripts/prepare_dataset.py --input data\raw\<file>.csv`
4. `python scripts/train_model.py --model distilbert`
5. `python scripts/evaluate_model.py`

## Explicit non-claims

- All metrics were computed on the SYNTHETIC sample dataset (`source=synthetic`).
- These metrics must never be quoted as real-world model performance.
- No real customer review data is included in this repository.
- BERT comparison run (`--model bert`) has not been executed; the pipeline supports it.
- Docker build/up has not been executed in this workspace.
