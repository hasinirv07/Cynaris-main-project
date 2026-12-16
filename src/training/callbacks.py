"""Trainer callbacks: early stopping and structured epoch logging."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils import get_logger

logger = get_logger(__name__)


def build_early_stopping(patience: int):
    """Return the HuggingFace early-stopping callback for the given patience."""
    from transformers import EarlyStoppingCallback

    return EarlyStoppingCallback(early_stopping_patience=patience)


class EpochLoggingCallback:
    """Append one JSON line per logging event to a training log file.

    The JSONL output feeds the later loss/F1 training curves without requiring
    access to Trainer internals after the process exits.
    """

    def __init__(self, log_path: str | Path):
        from transformers import TrainerCallback

        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        class _Callback(TrainerCallback):
            def on_log(__self, args, state, control, logs=None, **kwargs):  # noqa: N805
                if not logs:
                    return
                entry = {"step": state.global_step, "epoch": round(state.epoch or 0.0, 4)}
                entry.update({key: float(value) for key, value in logs.items()
                              if isinstance(value, (int, float))})
                with Path(self.log_path).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

        self.callback = _Callback()

    def __call__(self):  # pragma: no cover - convenience accessor
        return self.callback
