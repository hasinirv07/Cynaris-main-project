"""Page: aggregated analytics over the stored prediction history."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import fetch_analytics  # noqa: E402
from frontend.components.charts import daily_trend_lines, sentiment_distribution_bar  # noqa: E402
from frontend.components.metric_cards import render_metrics  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402

render_sidebar()
st.title("Analytics Dashboard")

analytics = fetch_analytics()
if analytics is None:
    st.warning(
        "Analytics require the FastAPI backend and its SQLite history. Start the API "
        "with `python scripts/run_api.py`, make some predictions, then reload this page."
    )
    st.stop()

render_metrics(analytics.get("sentiment_counts", {}), analytics.get("average_confidence"))
st.metric("Total predictions", analytics.get("total_predictions", 0))

st.plotly_chart(sentiment_distribution_bar(analytics.get("sentiment_counts", {})), use_container_width=True)
trend = analytics.get("daily_trend", {})
if trend:
    st.plotly_chart(daily_trend_lines(trend), use_container_width=True)
else:
    st.info("No trend data yet; predictions from a single day have no trend line.")
