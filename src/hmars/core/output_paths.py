"""Runtime-resolvable output paths for production and isolated tests."""

from __future__ import annotations

import os
from pathlib import Path


OUTPUT_ROOT_ENV = "HMARS_OUTPUT_ROOT"
DEFAULT_OUTPUT_ROOT = Path("outputs")


def resolve_output_path(path: str | Path) -> Path:
    """Resolve a legacy ``outputs`` path through the configured output root.

    Explicit absolute paths and relative paths outside ``outputs`` are preserved.
    Tests can therefore redirect every default artifact write by setting
    ``HMARS_OUTPUT_ROOT`` without changing the process working directory.
    """

    candidate = Path(path)
    configured_root = str(os.getenv(OUTPUT_ROOT_ENV, "") or "").strip()
    if not configured_root or candidate.is_absolute():
        return candidate

    normalized = candidate.as_posix().replace("\\", "/")
    default_root = DEFAULT_OUTPUT_ROOT.as_posix()
    if normalized == default_root:
        return Path(configured_root)
    prefix = f"{default_root}/"
    if normalized.startswith(prefix):
        return Path(configured_root) / Path(normalized[len(prefix) :])
    return candidate
