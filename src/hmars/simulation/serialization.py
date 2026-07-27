"""Serialization helpers for simulation outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.simulation.schemas import SimulationRunResult
from hmars.utils.time_utils import utc_now_str


def to_jsonable(obj: Any) -> Any:
    """Convert objects to JSONable structures."""

    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list | tuple | set):
        return [to_jsonable(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    return obj


def save_simulation_result(result: SimulationRunResult, output_dir: str = "outputs/schedules") -> str:
    """Save simulation result JSON and return path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"simulation_result_{timestamp}.json"
    result.saved_path = str(output_path)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(to_jsonable(result), file, ensure_ascii=False, indent=2)
    return str(output_path)


def save_simulation_report(report: str, output_dir: str = "outputs/reports") -> str:
    """Save simulation report markdown and return path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"simulation_report_{timestamp}.md"
    output_path.write_text(report, encoding="utf-8")
    return str(output_path)
