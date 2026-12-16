"""Request-scoped dependencies exposing state prepared at application startup."""

from __future__ import annotations

from fastapi import Request

from src.database.repository import PredictionRepository
from src.inference.predictor import SentimentPredictor


def get_predictor(request: Request) -> SentimentPredictor:
    """Return the process-wide predictor stored on app.state."""
    return request.app.state.predictor


def get_repository(request: Request) -> PredictionRepository:
    """Return the prediction repository stored on app.state."""
    return request.app.state.repository
