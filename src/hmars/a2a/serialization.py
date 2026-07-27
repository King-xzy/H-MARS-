"""Serialization helpers for A2A messages and opinions."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


def to_jsonable(obj: Any) -> Any:
    """Convert Pydantic, dataclass, Enum, Path, and containers to JSONable values."""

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


def save_a2a_messages(messages: list[Any], output_dir: str = "outputs/agent_traces", run_id: str | None = None) -> str:
    """Save A2A messages to a JSON file and return the file path."""

    return _save_json(messages, "a2a_messages", output_dir, run_id=run_id, item_key="messages")


def save_a2a_opinions(opinions: list[Any], output_dir: str = "outputs/agent_traces", run_id: str | None = None) -> str:
    """Save A2A opinions to a JSON file and return the file path."""

    return _save_json(opinions, "a2a_opinions", output_dir, run_id=run_id, item_key="opinions")


def _save_json(items: list[Any], prefix: str, output_dir: str, run_id: str | None = None, item_key: str = "items") -> str:
    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"{prefix}_{timestamp}.json"
    enriched_items = _with_run_id(to_jsonable(items), run_id)
    payload = {
        "run_id": run_id,
        "created_at": utc_now_str(),
        f"{item_key[:-1] if item_key.endswith('s') else item_key}_count": len(enriched_items) if isinstance(enriched_items, list) else 0,
        item_key: enriched_items,
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return str(output_path)


def _with_run_id(items: Any, run_id: str | None) -> Any:
    if not run_id or not isinstance(items, list):
        return items
    enriched = []
    for item in items:
        if isinstance(item, dict):
            copy = dict(item)
            copy.setdefault("run_id", run_id)
            metadata = copy.get("metadata", {})
            if isinstance(metadata, dict):
                copy["metadata"] = {**metadata, "run_id": metadata.get("run_id", run_id)}
            else:
                copy["metadata"] = {"run_id": run_id}
            enriched.append(copy)
        else:
            enriched.append(item)
    return enriched
