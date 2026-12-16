"""Page: classify a single review with confidence and backend provenance."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from frontend.api_client import predict_review  # noqa: E402
from frontend.components.metric_cards import render_status_cards  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402

render_sidebar()
st.title("Single Review Sentiment Analysis")

review_text = st.text_area(
    "Enter a customer review",
    height=150,
    placeholder="e.g. Product delivery was fast but the strap broke within a week",
)

if st.button("Predict sentiment", disabled=not review_text.strip()):
    prediction = predict_review(review_text)
    if prediction.get("backend") == "baseline":
        st.info("Served by the trained TF-IDF baseline (no fine-tuned transformer checkpoint yet).")

    st.subheader(f"Sentiment: {prediction['sentiment'].upper()}")
    st.metric("Confidence", f"{float(prediction['confidence']):.3f}")
    if prediction.get("low_confidence"):
        st.warning("Low-confidence prediction; consider human review.")
    render_status_cards(
        prediction.get("backend", "unknown"),
        bool(prediction.get("sentiment")),
        prediction.get("prediction_id") is not None,
    )
