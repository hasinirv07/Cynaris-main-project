"""API exception types and JSON error handlers."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from src.utils import get_logger

logger = get_logger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when predictions are requested without a usable model backend."""


class ReviewValidationError(ValueError):
    """Raised when a review cannot be processed into a prediction."""


class StorageError(RuntimeError):
    """Raised when prediction persistence fails."""


def register_exception_handlers(app) -> None:
    """Attach uniform JSON error responses to the FastAPI application."""

    @app.exception_handler(ModelUnavailableError)
    async def _model_unavailable(_: Request, exc: ModelUnavailableError):
        logger.error("Model unavailable: %s", exc)
        return JSONResponse(status_code=503, content={"detail": str(exc), "error": "model_unavailable"})

    @app.exception_handler(ReviewValidationError)
    async def _invalid_review(_: Request, exc: ReviewValidationError):
        return JSONResponse(status_code=400, content={"detail": str(exc), "error": "invalid_review"})

    @app.exception_handler(StorageError)
    async def _storage_failure(_: Request, exc: StorageError):
        logger.error("Storage failure: %s", exc)
        return JSONResponse(status_code=500, content={"detail": str(exc), "error": "storage_failure"})

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled API error")
        return JSONResponse(status_code=500, content={"detail": "internal server error", "error": "internal_error"})
