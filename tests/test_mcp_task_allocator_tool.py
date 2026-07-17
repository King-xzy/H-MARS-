"""Tests for MRTA allocation through MCP-style tools."""

from __future__ import annotations

from hmars.mcp_tools.task_allocator_tool import TaskAllocatorTool
from hmars.mcp_tools.warehouse_state_tool import WarehouseStateTool
from hmars.mcp_tools.wes_tool import WESTool


def test_mcp_tools_generate_allocation_plans() -> None:
    """WarehouseStateTool, WESTool, and TaskAllocatorTool should compose."""

    state = WarehouseStateTool().run({"data_dir": "data/sample", "include_state": True}).result["state"]
    wes_result = WESTool().run({"state": state, "current_time": 0}).result
    allocation_output = TaskAllocatorTool().run(
        {
            "waves": wes_result["waves"],
            "robots": state["robots"],
            "warehouse_map": state["warehouse_map"],
        }
    )

    assert allocation_output.success is True
    assert len(allocation_output.result["plans"]) > 0
    assert allocation_output.result["summary"]["plan_count"] > 0
