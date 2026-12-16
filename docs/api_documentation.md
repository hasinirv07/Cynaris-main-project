# API Documentation

Base URL (local): `http://127.0.0.1:8000`. Interactive Swagger UI: `/docs`. All endpoints return
JSON. Every prediction payload includes `backend` (`transformer` or `baseline`) and `model_version`.

## GET /health
Liveness plus readiness. Response: `status`, `model_backend`, `model_ready`, `database_ready`, `timestamp`.
Status codes: 200.

## GET /model/info
Backend provenance. Response: `backend`, `model_version`, `ready`, `labels`, `label_mapping`,
`training_summary` (recorded artefact contents, possibly empty). Status codes: 200.

## POST /predict
Body: `{"text": "<review>"}` (1..5000 chars). Response: `sentiment` (`negative|neutral|positive`),
`confidence` (0..1), `low_confidence` (true below the configured 0.60 threshold), `backend`,
`model_version`, `prediction_id` (stored SQLite row id), `timestamp`.
Errors: 422 invalid/oversized text; 503 when no model backend is loaded.

## POST /predict/batch
Body: `{"reviews": ["...", "..."]}` (1..500 items). Response: `results` (per-item sentiment,
confidence, `low_confidence`, or `error` for unusable items), `sentiment_counts`, `total`,
`backend`, `model_version`, `timestamp`. Successful items are persisted like single predictions.
Errors: 422 invalid payload; 503 no backend.

## GET /history?limit=20
Most recent stored predictions, newest first (`limit` 1..200). Response: `items`
(`prediction_id`, `review_text`, `predicted_sentiment`, `confidence`, `model_backend`,
`model_version`, `created_at`) and `count`.

## GET /analytics
Aggregates over stored predictions: `total_predictions`, `average_confidence`,
`sentiment_counts`, `daily_trend` (per-day per-sentiment counts).

## Error envelope
Failures return `{"detail": "...", "error": "model_unavailable|invalid_review|storage_failure|internal_error"}`
with the matching HTTP status (503/400/500). Pydantic validation failures use FastAPI's standard
422 body.
