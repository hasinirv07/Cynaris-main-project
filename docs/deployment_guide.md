# Deployment Guide

## Local development

1. Install per `docs/installation_guide.md`.
2. Prepare data and train at least one model:
   `python scripts/prepare_dataset.py`, then `python scripts/train_model.py --model baseline`
   (fast) and/or `--model distilbert`.
3. Start the API: `python scripts/run_api.py` (Swagger UI at http://127.0.0.1:8000/docs).
4. Start the dashboard in a second terminal: `streamlit run frontend/app.py`.
5. Generate reports: `python scripts/evaluate_model.py` and `python scripts/generate_report.py`.

## Docker deployment

```
docker compose build
docker compose up
```

- `api` service: uvicorn on port 8000, healthchecked via `/health`, SQLite stored at
  `/app/database/predictions.db` on the bind-mounted `./database` directory.
- `frontend` service: Streamlit on port 8501, configured with `API_URL=http://api:8000`.
- `models/`, `reports/`, `logs/` are bind-mounted so trained artefacts and metrics persist across
  container rebuilds.

## Operational notes

- The API starts even without a model backend but returns 503 from `/predict` until a model is
  trained; `/health` reports `model_ready=false` in that state.
- Predictor backend selection prefers the newest `models/trained/run-*/metadata.json` checkpoint
  and falls back to `models/trained/baseline_model.joblib`.
- Rotate logs via the rotating file handler configured in `config/logging_config.yaml`.
- For real deployments, replace the synthetic sample dataset with a registered real dataset and
  re-run training/evaluation before quoting any performance numbers.
