"""FastAPI application entrypoint.

Run from the project root:
    python scripts/run_api.py
    uvicorn api.main:app --host 0.0.0.0 --port 8000
Swagger UI: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.exceptions import register_exception_handlers
from api.routes import ALL_ROUTERS
from src.database import PredictionRepository, get_session_factory, init_database
from src.inference.predictor import get_shared_predictor
from src.utils import get_logger
from src import __version__

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise database schema and the shared model backend at startup."""
    init_database()
    app.state.repository = PredictionRepository(get_session_factory())
    app.state.predictor = get_shared_predictor()
    if not app.state.predictor.ready:
        logger.error("Starting WITHOUT a model backend; /predict will return 503 until a model is trained")
    else:
        logger.info(
            "API ready with backend=%s version=%s",
            app.state.predictor.backend,
            app.state.predictor.model_version,
        )
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Indian Product Review Sentiment Analysis API",
        version=__version__,
        description=(
            "Classifies Indian e-commerce product reviews as positive, neutral or "
            "negative. Reports the active backend (fine-tuned transformer when "
            "available, otherwise the trained TF-IDF baseline) on every response."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in ALL_ROUTERS:
        app.include_router(router)
    register_exception_handlers(app)
    return app


app = create_app()
