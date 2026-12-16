"""Checkpoint and run-directory management for training runs."""

from __future__ import annotations

from pathlib import Path

from src.utils import get_logger, project_path, utc_timestamp

logger = get_logger(__name__)


class CheckpointManager:
    """Create timestamped run directories under models/checkpoints and trained."""

    def __init__(self, checkpoints_dir: str, trained_dir: str):
        self.checkpoints_root = project_path(checkpoints_dir)
        self.trained_root = project_path(trained_dir)
        self.run_id = utc_timestamp().replace(":", "").replace("-", "")

    @property
    def checkpoint_dir(self) -> Path:
        """Directory HuggingFace Trainer writes per-epoch checkpoints into."""
        path = self.checkpoints_root / f"run-{self.run_id}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def final_model_dir(self) -> Path:
        """Directory where the best model artefacts are persisted."""
        path = self.trained_root / f"run-{self.run_id}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def prune_checkpoints(self, keep: int = 1) -> None:
        """Remove older checkpoint-* folders so disk usage stays bounded."""
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint-*"))
        removable = checkpoints[:-keep] if len(checkpoints) > keep else []
        for folder in removable:
            logger.info("Pruning old checkpoint %s", folder)
            for file in folder.rglob("*"):
                if file.is_file():
                    file.unlink()
            folder.rmdir()
