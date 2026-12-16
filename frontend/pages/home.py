"""Page: dashboard landing copy mirroring the main app page."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import backend_status  # noqa: E402
from frontend.components.metric_cards import render_status_cards  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402

render_sidebar()
st.title("Home Dashboard")

status = backend_status()
render_status_cards(
    status.get("backend", "unknown"),
    bool(status.get("ready")),
    bool(status.get("api_reachable")),
)

if status.get("backend") == "baseline":
    st.warning("Active backend is the TF-IDF baseline; no fine-tuned transformer checkpoint exists yet.")
st.markdown(
    "Use the sidebar pages to analyse single reviews, run bulk CSV analysis, inspect "
    "analytics, browse prediction history and review model information."
)
