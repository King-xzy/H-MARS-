"""Structured output parsing helpers for LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

from hmars.llm.schemas import StructuredLLMResult


def extract_json_from_text(text: str) -> str | None:
    """Extract a JSON object from plain text or markdown code blocks."""

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if block:
        return block.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return None


def parse_json_response(text: str) -> StructuredLLMResult:
    """Parse JSON from an LLM response, with light repair for common issues."""

    candidate = extract_json_from_text(text)
    if candidate is None:
        return StructuredLLMResult(success=False, raw_text=text, error="No JSON object found")
    try:
        return StructuredLLMResult(success=True, data=json.loads(candidate), raw_text=text)
    except json.JSONDecodeError as exc:
        repaired = candidate.replace("'", '"').rstrip(",")
        try:
            return StructuredLLMResult(success=True, data=json.loads(repaired), raw_text=text, repaired=True)
        except json.JSONDecodeError:
            return StructuredLLMResult(success=False, raw_text=text, error=f"Invalid JSON: {exc}", repaired=True)


def safe_get(data: dict[str, Any], path: str, default=None):
    """Read a dotted path from a nested dict."""

    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def validate_required_keys(data: dict[str, Any], required_keys: list[str]) -> list[str]:
    """Return required dotted keys missing from data."""

    return [key for key in required_keys if safe_get(data, key) is None]
