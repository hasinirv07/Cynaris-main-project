"""Shared sidebar rendering for all dashboard pages."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import API_URL  # noqa: E402


def render_sidebar() -> None:
    """Render the persistent status sidebar."""
    with st.sidebar:
        st.title("🛍️ Review Sentiment")
        st.caption("Indian e-commerce review sentiment analysis")
        st.divider()
        st.markdown(f"**API:** `{API_URL}`")
        st.markdown("Labels: negative / neutral / positive")
        st.divider()
        st.markdown(
            "Backend provenance is reported on every prediction; the dashboard never "
            "labels baseline results as fine-tuned transformer results."
        )
