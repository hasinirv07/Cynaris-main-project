"""Single-review prediction endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_predictor, get_repository
from api.exceptions import ModelUnavailableError, ReviewValidationError, StorageError
from api.schemas import PredictResponse, ReviewRequest
from src.database.repository import PredictionRepository
from src.inference.predictor import SentimentPredictor
from src.utils import get_logger, utc_timestamp

logger = get_logger(__name__)

router = APIRouter(tags=["sentiment"])


@router.post("/predict", response_model=PredictResponse)
def predict(
    payload: ReviewRequest,
    predictor: SentimentPredictor = Depends(get_predictor),
    repository: PredictionRepository = Depends(get_repository),
) -> PredictResponse:
    """Classify one review as negative/neutral/positive and store the prediction."""
    if not predictor.ready:
        raise ModelUnavailableError("No model backend loaded; train a model first")

    try:
        prediction = predictor.predict(payload.text)
    except ValueError as exc:
        raise ReviewValidationError(str(exc)) from exc

    prediction_id = None
    try:
        record = repository.add(
            {
                "review_text": payload.text,
                "predicted_sentiment": prediction["sentiment"],
                "confidence": prediction["confidence"],
                "model_backend": prediction["backend"],
                "model_version": prediction["model_version"],
            }
        )
        prediction_id = record.id
    except Exception as exc:  # pragma: no cover - storage environment dependent
        logger.exception("Failed to persist prediction")
        raise StorageError("prediction could not be stored") from exc

    logger.info(
        "Predicted sentiment=%s confidence=%.3f backend=%s",
        prediction["sentiment"],
        prediction["confidence"],
        prediction["backend"],
    )
    return PredictResponse(
        sentiment=prediction["sentiment"],
        confidence=prediction["confidence"],
        low_confidence=prediction["low_confidence"],
        backend=prediction["backend"],
        model_version=prediction["model_version"],
        prediction_id=prediction_id,
        timestamp=utc_timestamp(),
    )
