"""Review/prediction table rendering with CSV download support."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st


def render_table(dataframe: pd.DataFrame, download_name: str = "predictions.csv") -> None:
    """Show a dataframe and expose a CSV download button for it."""
    if dataframe.empty:
        st.info("No rows to display yet.")
        return
    st.dataframe(dataframe, use_container_width=True)
    buffer = io.StringIO()
    dataframe.to_csv(buffer, index=False)
    st.download_button(
        "Download results as CSV",
        data=buffer.getvalue(),
        file_name=download_name,
        mime="text/csv",
    )
