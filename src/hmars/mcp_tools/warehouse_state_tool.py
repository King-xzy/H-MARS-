"""MCP-style tool for loading H-MARS warehouse state."""

from __future__ import annotations

from typing import Any

from hmars.data.repository import WarehouseRepository
from hmars.mcp_tools.base_tool import BaseTool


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
        return {
            "state": state if include_state else None,
            "summary": repository.summarize() if include_summary else {},
            "validation_messages": repository.validate(),
        }
