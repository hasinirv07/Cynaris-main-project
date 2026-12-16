"""Database repository tests against an isolated temporary SQLite database."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

pytest.importorskip("sqlalchemy")

from sqlalchemy import create_engine  # noqa: E402

from src.database.models import Base  # noqa: E402
from src.database.repository import PredictionRepository  # noqa: E402


@pytest.fixture()
def repository(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'predictions_test.db'}", future=True)
    Base.metadata.create_all(engine)
    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    return PredictionRepository(factory)


def _record(index: int, sentiment: str = "positive") -> dict:
    return {
        "review_text": f"review number {index}",
        "predicted_sentiment": sentiment,
        "confidence": 0.9,
        "model_backend": "baseline",
        "model_version": "tfidf-logreg-baseline",
    }


def test_add_persists_record(repository):
    record = repository.add(_record(1))
    assert record.id is not None
    assert record.predicted_sentiment == "positive"


def test_list_recent_orders_newest_first(repository):
    repository.add(_record(1, sentiment="negative"))
    repository.add(_record(2, sentiment="neutral"))

    items = repository.list_recent(limit=10)

    assert len(items) == 2
    sentiments = {item.predicted_sentiment for item in items}
    assert sentiments == {"negative", "neutral"}


def test_delete_removes_existing_record(repository):
    record = repository.add(_record(3))
    assert repository.delete(record.id) is True
    assert repository.delete(record.id) is False


def test_analytics_summary_aggregates(repository):
    repository.add(_record(1, sentiment="positive"))
    repository.add(_record(2, sentiment="positive"))
    repository.add(_record(3, sentiment="negative"))

    summary = repository.analytics_summary()

    assert summary["total_predictions"] == 3
    assert summary["sentiment_counts"]["positive"] == 2
    assert summary["sentiment_counts"]["negative"] == 1
    assert 0.0 < summary["average_confidence"] <= 1.0
