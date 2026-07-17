"""Tests for warehouse state and WES MCP-style tools."""

from __future__ import annotations

import json

from hmars.mcp_tools.serialization import to_jsonable
from hmars.mcp_tools.warehouse_state_tool import WarehouseStateTool
from hmars.mcp_tools.wes_tool import WESTool


def test_warehouse_state_tool_and_wes_tool_generate_jsonable_tasks() -> None:
    """WarehouseStateTool output should feed WESTool and stay JSON serializable."""

    state_output = WarehouseStateTool().run(
        {"data_dir": "data/sample", "include_state": True, "include_summary": True}
    )
    assert state_output.success is True
    assert state_output.result["state"]
    assert state_output.result["summary"]["robot_count"] > 0

    wes_output = WESTool().run({"state": state_output.result["state"], "current_time": 0})

    assert wes_output.success is True
    assert len(wes_output.result["tasks"]) > 0
    assert len(wes_output.result["waves"]) > 0
    json.dumps(to_jsonable(wes_output.result), ensure_ascii=False)
