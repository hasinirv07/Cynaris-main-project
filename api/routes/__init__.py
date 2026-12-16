"""API route modules."""

from api.routes import analytics, batch, health, sentiment

ALL_ROUTERS = (health.router, sentiment.router, batch.router, analytics.router)
