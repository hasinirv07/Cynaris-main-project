"""Page: upload a review CSV and download sentiment predictions for it."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from frontend.api_client import predict_batch
from frontend.components.charts import sentiment_distribution_bar
from frontend.components.review_table import render_table
from frontend.components.sidebar import render_sidebar

render_sidebar()
st.title("Bulk Review Analysis")

uploaded = st.file_uploader("Upload a CSV with a 'review_text' column", type=["csv"])
if uploaded is not None:
    dataframe = pd.read_csv(uploaded)
    if "review_text" not in dataframe.columns:
        st.error("The uploaded CSV must contain a 'review_text' column.")
        st.stop()

    reviews = dataframe["review_text"].astype(str).tolist()
    reviews = reviews[:500]
    st.caption(f"Analysing {len(reviews)} reviews (API batch limit is 500 per request).")

    with st.spinner("Classifying reviews..."):
        outcome = predict_batch(reviews)

    st.subheader("Sentiment distribution")
    st.plotly_chart(
        sentiment_distribution_bar(outcome.get("sentiment_counts", {})),
        use_container_width=True,
    )

    st.subheader("Predictions")
    results_list = outcome.get("results", [])

    # Build output dataframe safely without any join
    output_rows = []
    for item in results_list:
        idx = item.get("index", 0)
        row = {
            "review_text": item.get("review_text", ""),
            "sentiment": item.get("sentiment", "error"),
            "confidence": item.get("confidence", 0.0),
            "low_confidence": item.get("low_confidence", False),
        }
        # Add any extra columns from the original dataframe
        if idx < len(dataframe):
            for col in dataframe.columns:
                if col != "review_text":
                    row[col] = dataframe.iloc[idx][col]
        output_rows.append(row)

    output_df = pd.DataFrame(output_rows)
    render_table(output_df, "bulk_predictions.csv")

    if outcome.get("backend") == "baseline":
        st.info("Predictions produced by the trained TF-IDF baseline backend.")
