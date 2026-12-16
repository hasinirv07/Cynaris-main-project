"""Thin client for the FastAPI backend with a local-prediction fallback.

Pages call these helpers so they keep working when the API is not running
(single/bulk predictions are then computed in-process; history and analytics
require the API because they read the SQLite store).
"""

from __future__ import annotations

import os

import requests

from src.utils import get_logger

logger = get_logger(__name__)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
_TIMEOUT_SECONDS = 5


def _get(path: str):
    """GET a JSON endpoint, returning (payload, ok)."""
    try:
        response = requests.get(f"{API_URL}{path}", timeout=_TIMEOUT_SECONDS)
        return response.json(), response.ok
    except requests.RequestException:
        return None, False


def api_reachable() -> bool:
    """True when GET /health succeeds."""
    _, ok = _get("/health")
    return ok


def backend_status() -> dict:
    """Combine API health/model info with local backend knowledge."""
    health, health_ok = _get("/health")
    info, info_ok = _get("/model/info")

    if health_ok:
        return {
            "backend": health.get("model_backend"),
            "ready": health.get("model_ready"),
            "api_reachable": True,
            "training_summary": info if info_ok else {},
        }

    from src.inference.predictor import get_shared_predictor

    predictor = get_shared_predictor()
    return {
        "backend": predictor.backend,
        "ready": predictor.ready,
        "api_reachable": False,
        "training_summary": predictor.describe().get("training_summary", {}),
    }


def predict_review(text: str) -> dict:
    """Predict via the API when available, otherwise in-process."""
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=30)
        if response.ok:
            return response.json()
    except requests.RequestException:
        logger.warning("API unavailable; predicting locally")
    from src.inference.predictor import get_shared_predictor

    prediction = get_shared_predictor().predict(text)
    prediction["prediction_id"] = None
    return prediction


def predict_batch(reviews: list[str]) -> dict:
    """Batch-predict via the API when available, otherwise in-process."""
    try:
        response = requests.post(f"{API_URL}/predict/batch", json={"reviews": reviews}, timeout=120)
        if response.ok:
            return response.json()
    except requests.RequestException:
        logger.warning("API unavailable; batch predicting locally")
    from src.inference.batch_predictor import BatchPredictor

    return BatchPredictor().predict(reviews)


def fetch_history(limit: int = 20) -> list[dict]:
    """Return recent predictions from the API (requires the backend)."""
    payload, ok = _get(f"/history?limit={limit}")
    return payload.get("items", []) if ok and payload else []


def fetch_analytics() -> dict | None:
    """Return analytics aggregates from the API (requires the backend)."""
    payload, ok = _get("/analytics")
    return payload if ok and payload else None
