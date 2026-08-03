"""MCP-style tool for loading H-MARS warehouse state."""

from __future__ import annotations

from typing import Any

from hmars.data.repository import WarehouseRepository
from hmars.mcp_tools.base_tool import BaseTool
from hmars.mcp_tools.planning_boundary import (
    planning_boundary_audit,
    project_planning_state,
)


class WarehouseStateTool(BaseTool):
    """Load warehouse state, summary, and validation messages."""

    name = "warehouse_state_tool"
    description = "Load H-MARS warehouse state from a data directory."
    tags = ["data", "warehouse"]
    input_schema = {
        "type": "object",
        "properties": {
            "data_dir": {"type": "string"},
            "include_state": {"type": "boolean"},
            "include_summary": {"type": "boolean"},
            "include_events": {"type": "boolean"},
        },
    }
    output_schema = {
        "type": "object",
        "properties": {"state": {"type": ["object", "null"]}, "summary": {"type": "object"}},
    }

    def __init__(self, default_data_dir: str = "data/sample"):
        """Create warehouse state tool."""

        self.default_data_dir = default_data_dir

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        data_dir = str(payload.get("data_dir", self.default_data_dir))
        include_state = bool(payload.get("include_state", True))
        include_summary = bool(payload.get("include_summary", True))
        repository = WarehouseRepository(data_dir)
        state = repository.load_state()
        include_events = bool(payload.get("include_events", True))
        state_payload = state if include_events else project_planning_state(state)
        summary = repository.summarize() if include_summary else {}
        if not include_events:
            summary = {
                key: value
                for key, value in summary.items()
                if key != "event_count"
            }
        return {
            "state": state_payload if include_state else None,
            "summary": summary,
            "validation_messages": repository.validate(),
            "planning_boundary": (
                planning_boundary_audit()
                if not include_events
                else None
            ),
        }
