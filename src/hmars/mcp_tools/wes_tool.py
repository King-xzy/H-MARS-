"""MCP-style wrapper for WESService."""

from __future__ import annotations

from typing import Any

from hmars.core.models import WarehouseState
from hmars.mcp_tools.base_tool import BaseTool
from hmars.wes.wave_service import WESService, save_wes_result


class WESTool(BaseTool):
    """Convert orders to tasks and task waves."""

    name = "wes_tool"
    description = "Run WES order-to-task and wave generation."
    tags = ["wes", "tasks"]
    input_schema = {"type": "object", "properties": {"state": {"type": "object"}, "current_time": {"type": "integer"}}}
    output_schema = {"type": "object", "properties": {"tasks": {"type": "array"}, "waves": {"type": "array"}}}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        state = WarehouseState(**payload["state"])
        result = WESService(current_time=int(payload.get("current_time", 0))).run(state)
        saved_path = save_wes_result(result) if payload.get("save_result", False) else None
        return {**result, "saved_path": saved_path}
