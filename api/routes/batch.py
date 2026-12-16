"""Batch prediction and prediction-history endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_predictor, get_repository
from api.exceptions import ModelUnavailableError
from api.schemas import (
    BatchItemResponse,
    BatchRequest,
    BatchResponse,
    HistoryItem,
    HistoryResponse,
)
from src.database.repository import PredictionRepository
from src.inference.batch_predictor import BatchPredictor
from src.inference.predictor import SentimentPredictor
from src.utils import utc_timestamp

router = APIRouter(tags=["batch"])


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(
    payload: BatchRequest,
    predictor: SentimentPredictor = Depends(get_predictor),
    repository: PredictionRepository = Depends(get_repository),
) -> BatchResponse:
    """Classify up to 500 reviews in one request and persist each prediction."""
    if not predictor.ready:
        raise ModelUnavailableError("No model backend loaded; train a model first")

    outcome = BatchPredictor(predictor).predict(payload.reviews)

    records = [
        {
            "review_text": item["review_text"],
            "predicted_sentiment": item["sentiment"],
            "confidence": item.get("confidence", 0.0),
            "model_backend": predictor.backend,
            "model_version": predictor.model_version,
        }
        for item in outcome["results"]
        if "sentiment" in item
    ]
    if records:
        repository.add_many(records)

    return BatchResponse(
        results=[BatchItemResponse(**item) for item in outcome["results"]],
        sentiment_counts=outcome["sentiment_counts"],
        total=outcome["total"],
        backend=predictor.backend,
        model_version=predictor.model_version,
        timestamp=utc_timestamp(),
    )


@router.get("/history", response_model=HistoryResponse)
def history(
    limit: int = Query(default=20, ge=1, le=200),
    repository: PredictionRepository = Depends(get_repository),
) -> HistoryResponse:
    """Return the most recent persisted predictions, newest first."""
    records = repository.list_recent(limit=limit)
    return HistoryResponse(
        items=[HistoryItem(**record.to_dict()) for record in records],
        count=len(records),
    )
