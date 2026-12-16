"""Small filesystem / serialisation helpers used across the project."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

#: Absolute path to the project root (sentiment-analysis-india/).
#: src/utils/helpers.py -> parents[0]=utils, [1]=src, [2]=project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "config"


def project_path(relative_path: str | Path) -> Path:
    """Resolve a project-relative path (e.g. ``data/raw``) to an absolute one."""
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = project_path(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_yaml_config(file_name: str) -> dict[str, Any]:
    """Load a YAML file from config/ and return it as a dictionary.

    Raises:
        FileNotFoundError: if the config file does not exist.
        yaml.YAMLError: if the file is not valid YAML.
    """
    config_path = CONFIG_DIR / file_name
    if not config_path.exists():
        raise FileNotFoundError(f"Missing configuration file: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: str | Path) -> Any:
    """Load and return JSON content from ``path``."""
    resolved = project_path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: Any, path: str | Path) -> Path:
    """Serialise ``data`` to ``path`` as pretty-printed UTF-8 JSON."""
    resolved = project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    return resolved


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
