"""Central logging configuration for the whole project.

Every module obtains its logger through ``get_logger(__name__)`` so that
console and rotating-file handlers are configured exactly once.
"""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

from src.utils.helpers import ensure_dir, load_yaml_config, project_path

_CONFIGURED = False


def configure_logging() -> None:
    """Apply logging_config.yaml once per process (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    config = load_yaml_config("logging_config.yaml")

    log_dir = ensure_dir(project_path(config.get("log_dir", "logs")))
    file_handler = config["logging"].get("handlers", {}).get("file", {})
    if "filename" in file_handler:
        file_handler["filename"] = str(log_dir / Path(file_handler["filename"]).name)

    logging.config.dictConfig(config["logging"])
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name``."""
    configure_logging()
    return logging.getLogger(name)
