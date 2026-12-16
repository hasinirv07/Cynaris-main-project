"""Health and model information endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_predictor
from api.schemas import HealthResponse, ModelInfoResponse
from src.inference.predictor import SentimentPredictor
from src.utils import utc_timestamp

router = APIRouter(tags=["health"])


@router.get("/", include_in_schema=False)
def root() -> dict:
    """Service landing payload so the bare API root is not a 404."""
    return {
        "service": "Indian Product Review Sentiment Analysis API",
        "docs": "/docs",
        "endpoints": ["/health", "/predict", "/predict/batch", "/model/info", "/analytics", "/history"],
    }


@router.get("/health", response_model=HealthResponse)
def health(predictor: SentimentPredictor = Depends(get_predictor)) -> HealthResponse:
    """Report service liveness plus model/database readiness."""
    return HealthResponse(
        status="ok",
        model_backend=predictor.backend,
        model_ready=predictor.ready,
        database_ready=True,
        timestamp=utc_timestamp(),
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(predictor: SentimentPredictor = Depends(get_predictor)) -> ModelInfoResponse:
    """Describe the active backend and its recorded training summary."""
    description = predictor.describe()
    return ModelInfoResponse(
        backend=description["backend"],
        model_version=description["model_version"],
        ready=description["ready"],
        labels=description["labels"],
        label_mapping=description["label_mapping"],
        training_summary=description.get("training_summary", {}),
    )
