"""Reproducibility helpers: seed every random source we use."""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs where those libraries exist.

    NumPy and PyTorch are optional at this stage of the project (Milestone 1
    runs on pandas only), so imports are guarded.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:  # pragma: no cover - environment dependent
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    try:  # pragma: no cover - torch arrives in Milestone 2
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
