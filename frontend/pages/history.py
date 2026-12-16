"""Page: recent stored predictions."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend.api_client import fetch_history  # noqa: E402
from frontend.components.review_table import render_table  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402

render_sidebar()
st.title("Prediction History")

limit = st.slider("Number of predictions to show", min_value=5, max_value=200, value=20, step=5)
items = fetch_history(limit)

if not items:
    st.warning("No stored predictions yet, or the FastAPI backend is not running.")
    st.stop()

dataframe = pd.DataFrame(items)
render_table(dataframe, "prediction_history.csv")
