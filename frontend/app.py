"""Streamlit dashboard entrypoint.

Run from the project root:
    streamlit run frontend/app.py
Pages under frontend/pages/ are registered automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import backend_status  # noqa: E402

st.set_page_config(
    page_title="Indian Review Sentiment Analysis",
    page_icon="🛍️",
    layout="wide",
)


def render_home() -> None:
    """Render the dashboard landing page."""
    st.title("Indian Product Review Sentiment Analysis")
    st.caption("DistilBERT/BERT fine-tuning pipeline with a TF-IDF baseline, FastAPI backend and SQLite history.")

    status = backend_status()
    st.subheader("System status")
    col1, col2, col3 = st.columns(3)
    col1.metric("Model backend", status.get("backend", "unknown"))
    col2.metric("Model ready", str(status.get("ready", False)))
    col3.metric("API reachable", str(status.get("api_reachable", False)))

    if status.get("backend") == "baseline":
        st.warning(
            "The active backend is the TF-IDF baseline because no fine-tuned transformer "
            "checkpoint exists yet. Run scripts/train_model.py --model distilbert to switch."
        )
    if not status.get("api_reachable", False):
        st.info(
            "The FastAPI backend is not reachable; pages fall back to direct local "
            "prediction. Start it with `python scripts/run_api.py` for full history and analytics."
        )

    st.subheader("Pages")
    st.markdown(
        "- **Single Review Analysis** – classify one review with confidence\n"
        "- **Bulk Analysis** – upload a CSV of reviews and download predictions\n"
        "- **Analytics** – sentiment distribution and daily prediction trends\n"
        "- **Prediction History** – recent stored predictions\n"
        "- **Model Information** – backend provenance and recorded training metrics"
    )


render_home()
