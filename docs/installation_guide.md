# Installation Guide

## Requirements

- Python 3.12 (3.10+ expected to work)
- ~4 GB free disk for CPU torch + transformer weights
- Internet access for the first HuggingFace checkpoint download

## Local setup

```
cd sentiment-analysis-india
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
copy .env.example .env            # adjust if needed
```

## Pipeline commands (run from the project root)

| Phase | Command |
| --- | --- |
| Regenerate synthetic sample | `python scripts/download_dataset.py --generate-sample` |
| Register a real dataset | `python scripts/download_dataset.py --input path\to\reviews.csv` |
| Prepare splits | `python scripts/prepare_dataset.py` |
| Train baseline | `python scripts/train_model.py --model baseline` |
| Train DistilBERT | `python scripts/train_model.py --model distilbert` |
| Train BERT (comparison) | `python scripts/train_model.py --model bert` |
| Evaluate active backend | `python scripts/evaluate_model.py` |
| Generate final report | `python scripts/generate_report.py` |
| Start API | `python scripts/run_api.py` |
| Start dashboard | `streamlit run frontend/app.py` |
| Run tests | `python -m pytest tests -q` |

## Docker

```
docker compose build
docker compose up
```

The API serves at http://localhost:8000 (Swagger UI at /docs); the dashboard at
http://localhost:8501. Model, report, log and database directories are bind-mounted so artefacts
persist between container restarts.
