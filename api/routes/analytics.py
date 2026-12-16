"""Aggregated analytics endpoint over stored predictions."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_repository
from api.schemas import AnalyticsResponse
from src.database.repository import PredictionRepository

router = APIRouter(tags=["analytics"])


@router.get("/analytics", response_model=AnalyticsResponse)
def analytics(repository: PredictionRepository = Depends(get_repository)) -> AnalyticsResponse:
    """Return prediction totals, class counts, average confidence and daily trends."""
    summary = repository.analytics_summary()
    return AnalyticsResponse(**summary)
