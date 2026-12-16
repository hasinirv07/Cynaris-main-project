"""Plotly chart builders used by the analytics and home pages."""

from __future__ import annotations

import plotly.graph_objects as go


def sentiment_distribution_bar(counts: dict[str, int]) -> go.Figure:
    """Bar chart of prediction counts per sentiment class."""
    labels = ["negative", "neutral", "positive"]
    values = [counts.get(label, 0) for label in labels]
    figure = go.Figure(
        data=[go.Bar(x=labels, y=values, marker_color=["#d62728", "#7f7f7f", "#2ca02c"])]
    )
    figure.update_layout(title="Sentiment distribution", xaxis_title="Sentiment", yaxis_title="Count")
    return figure


def daily_trend_lines(trend: dict[str, dict[str, int]]) -> go.Figure:
    """Multi-line chart of per-day sentiment counts."""
    days = sorted(trend.keys())
    labels = ["negative", "neutral", "positive"]
    figure = go.Figure()
    for label in labels:
        figure.add_trace(
            go.Scatter(
                x=days,
                y=[trend[day].get(label, 0) for day in days],
                mode="lines+markers",
                name=label,
            )
        )
    figure.update_layout(title="Daily prediction trend", xaxis_title="Day", yaxis_title="Count")
    return figure
