"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

ALLOWED_LABELS = ("negative", "neutral", "positive")


class ReviewRequest(BaseModel):
    """Single review prediction request."""

    text: str = Field(min_length=1, max_length=5000, description="Raw customer review text")


class PredictionResult(BaseModel):
    """Outcome of one prediction."""

    sentiment: str = Field(description="One of negative, neutral, positive")
    confidence: float = Field(ge=0.0, le=1.0)
    low_confidence: bool
    backend: str = Field(description="transformer or baseline")
    model_version: str


class PredictResponse(PredictionResult):
    """Prediction result plus persistence and timing information."""

    prediction_id: int | None = None
    timestamp: str


class BatchRequest(BaseModel):
    """Batch prediction request."""

    reviews: list[str] = Field(min_length=1, max_length=500, description="Raw review texts")


class BatchItemResponse(BaseModel):
    """One item inside a batch response."""

    index: int
    review_text: str
    sentiment: str | None = None
    confidence: float | None = None
    low_confidence: bool | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    """Batch prediction results with aggregate counts."""

    results: list[BatchItemResponse]
    sentiment_counts: dict[str, int]
    total: int
    backend: str
    model_version: str
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Backend provenance and training information."""

    backend: str
    model_version: str
    ready: bool
    labels: list[str]
    label_mapping: dict[str, str]
    training_summary: dict[str, Any]


class AnalyticsResponse(BaseModel):
    """Aggregated prediction history statistics."""

    total_predictions: int
    average_confidence: float
    sentiment_counts: dict[str, int]
    daily_trend: dict[str, dict[str, int]]


class HistoryItem(BaseModel):
    """One persisted prediction."""

    prediction_id: int
    review_text: str
    predicted_sentiment: str
    confidence: float
    model_backend: str
    model_version: str
    created_at: str | None = None


class HistoryResponse(BaseModel):
    """Recent predictions listing."""

    items: list[HistoryItem]
    count: int


class HealthResponse(BaseModel):
    """Liveness and backend readiness payload."""

    status: str
    model_backend: str
    model_ready: bool
    database_ready: bool
    timestamp: str
