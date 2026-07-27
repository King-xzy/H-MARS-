"""Serialization helpers for MCP-style tool inputs, outputs, and logs."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.mcp_tools.schemas import ToolCallLog
from hmars.utils.time_utils import utc_now_str


def to_jsonable(obj: Any) -> Any:
    """Convert common Python, Pydantic, dataclass, and Enum values to JSONable data."""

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


def summarize_payload(payload: dict[str, Any], max_items: int = 5) -> dict[str, Any]:
    """Create a compact log summary without dumping huge nested payloads."""

    summary: dict[str, Any] = {}
    for index, (key, value) in enumerate(payload.items()):
        if index >= max_items:
            summary["..."] = f"{len(payload) - max_items} more keys"
            break
        if isinstance(value, list):
            summary[key] = {"type": "list", "count": len(value)}
        elif isinstance(value, dict):
            summary[key] = {"type": "dict", "keys": list(value.keys())[:max_items], "key_count": len(value)}
        else:
            summary[key] = to_jsonable(value)
    return summary


def save_tool_logs(logs: list[ToolCallLog], output_dir: str = "outputs/agent_traces") -> str:
    """Save tool call logs to a JSON file and return its path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"tool_calls_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump([to_jsonable(log) for log in logs], file, ensure_ascii=False, indent=2)
    return str(output_path)
