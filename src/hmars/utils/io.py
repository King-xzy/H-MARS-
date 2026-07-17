"""Input and output helpers for structured H-MARS artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str) -> None:
    """Create a directory if it does not already exist."""

    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: dict[str, Any], path: str) -> None:
    """Save a dictionary as formatted JSON."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: str) -> dict[str, Any]:
    """Load a JSON object from disk."""

    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data
