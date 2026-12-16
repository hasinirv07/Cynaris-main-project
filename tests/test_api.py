"""API endpoint tests (skip when FastAPI/httpx are unavailable).

These tests exercise the real app lifecycle: startup loads the SQLite schema
and whichever model artefact exists (currently the trained baseline).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_backend(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_backend"] in {"transformer", "baseline", "none"}


def test_predict_returns_valid_payload(client):
    response = client.post("/predict", json={"text": "Great product, delivered quickly"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["sentiment"] in {"negative", "neutral", "positive"}
    assert 0.0 <= payload["confidence"] <= 1.0
    assert payload["backend"] in {"transformer", "baseline"}
    assert payload["timestamp"]


def test_predict_rejects_empty_text(client):
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_rejects_oversized_text(client):
    response = client.post("/predict", json={"text": "x" * 6000})
    assert response.status_code == 422


def test_batch_predict_returns_counts(client):
    reviews = ["excellent item", "worst purchase ever", "it is okay"]
    response = client.post("/predict/batch", json={"reviews": reviews})
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    assert len(payload["results"]) == 3
    assert sum(payload["sentiment_counts"].values()) == 3


def test_batch_rejects_empty_list(client):
    response = client.post("/predict/batch", json={"reviews": []})
    assert response.status_code == 422


def test_model_info_endpoint(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload["labels"]) == {"negative", "neutral", "positive"}
    assert "label_mapping" in payload


def test_history_endpoint_returns_items(client):
    response = client.get("/history?limit=5")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == len(payload["items"])


def test_analytics_endpoint_structure(client):
    response = client.get("/analytics")
    assert response.status_code == 200
    payload = response.json()
    assert "total_predictions" in payload
    assert "sentiment_counts" in payload
    assert "daily_trend" in payload
