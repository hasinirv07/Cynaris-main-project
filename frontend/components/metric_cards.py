"""Metric card rendering helpers."""

from __future__ import annotations

import streamlit as st


def render_metrics(counts: dict[str, int], average_confidence: float | None = None) -> None:
    """Render sentiment count metric cards plus optional average confidence."""
    columns = st.columns(len(counts) + (1 if average_confidence is not None else 0))
    for column, (label, value) in zip(columns, counts.items()):
        column.metric(label.capitalize(), value)
    if average_confidence is not None:
        columns[-1].metric("Avg confidence", f"{average_confidence:.3f}")


def render_status_cards(backend: str, ready: bool, api_reachable: bool) -> None:
    """Render backend/API status cards."""
    column1, column2, column3 = st.columns(3)
    column1.metric("Model backend", backend)
    column2.metric("Model ready", str(ready))
    column3.metric("API reachable", str(api_reachable))
