"""Page: backend provenance, label mapping and recorded training metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from frontend.components.sidebar import render_sidebar

render_sidebar()
st.title("Model Information")

# ── Load model info directly from disk (no API needed) ──────────────────────
metrics_dir = PROJECT_ROOT / "reports" / "metrics"
trained_dir = PROJECT_ROOT / "models" / "trained"

# Active backend
active_backend = "unknown"
active_version = "unknown"
runs = sorted(
    [p for p in trained_dir.glob("run-*") if (p / "metadata.json").exists()],
    key=lambda p: p.name,
)
if runs:
    meta = json.loads((runs[-1] / "metadata.json").read_text(encoding="utf-8"))
    active_backend = "transformer"
    active_version = meta.get("base_checkpoint", "distilbert-base-uncased")
elif (trained_dir / "baseline_model.joblib").exists():
    active_backend = "baseline"
    active_version = "tfidf-logreg-baseline"

st.metric("Active backend", active_backend)
st.metric("Model version", active_version)

st.markdown(
    "**Label mapping:** rating ≤ 2 → negative, rating = 3 → neutral, rating ≥ 4 → positive"
)
st.markdown("**Model class ids:** negative = 0, neutral = 1, positive = 2")

# ── Training summary ─────────────────────────────────────────────────────────
st.subheader("Training Metrics")

summary_files = sorted(metrics_dir.glob("training_summary_*.json"))
if not summary_files:
    st.warning("No training summary found yet; run scripts/train_model.py to record one.")
else:
    # Show the most recent transformer summary first, else baseline
    chosen = summary_files[-1]
    for f in summary_files:
        if "distilbert" in f.name or "bert" in f.name:
            chosen = f
            break

    summary = json.loads(chosen.read_text(encoding="utf-8"))
    st.caption(
        f"Source: `{chosen.name}` | Dataset: `{summary.get('dataset_source', 'unknown')}` | "
        f"Trained at: `{summary.get('trained_at', 'unknown')}`"
    )

    metrics_block = summary.get("metrics", {})
    rows = []
    for split_name, values in metrics_block.items():
        if isinstance(values, dict):
            rows.append({
                "split": split_name,
                "accuracy": round(values.get("accuracy", 0.0), 4),
                "macro_f1": round(values.get("macro_f1", 0.0), 4),
                "weighted_f1": round(values.get("weighted_f1", 0.0), 4),
            })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("Metrics format not recognised in the summary file.")

    st.caption(
        "⚠️ Metrics shown above were computed on the synthetic sample dataset. "
        "They validate the pipeline only and are not real-world performance numbers."
    )

# ── Evaluation summary ───────────────────────────────────────────────────────
eval_path = metrics_dir / "evaluation_summary.json"
if eval_path.exists():
    st.subheader("Evaluation on Test Split")
    eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
    st.markdown(eval_summary.get("classification_report_markdown", ""))
    st.caption(f"Test rows: {eval_summary.get('test_rows', 'unknown')} | "
               f"Dataset source: {eval_summary.get('dataset_source', 'unknown')}")
