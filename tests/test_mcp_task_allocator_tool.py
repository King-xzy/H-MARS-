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
    assert {
        plan["metrics"]["mrta_charging_resource_mode"]
        for plan in allocation_output.result["plans"]
    } == {"legacy_map_only"}


def test_task_allocator_tool_parses_authoritative_physical_chargers() -> None:
    """The MCP boundary must retain charger identity, status, and rate."""

    state = WarehouseStateTool().run(
        {"data_dir": "data/sample", "include_state": True}
    ).result["state"]
    wes_result = WESTool().run({"state": state, "current_time": 0}).result
    allocation_output = TaskAllocatorTool().run(
        {
            "waves": wes_result["waves"],
            "robots": state["robots"],
            "warehouse_map": state["warehouse_map"],
            "chargers": state["chargers"],
            "strategies": ["nearest_greedy"],
        }
    )

    assert allocation_output.success is True
    assert {
        plan["metrics"]["mrta_charging_resource_mode"]
        for plan in allocation_output.result["plans"]
    } == {"physical_registry"}
    assert {
        plan["metrics"]["mrta_registered_charger_count"]
        for plan in allocation_output.result["plans"]
    } == {len(state["chargers"])}


def test_task_allocator_tool_treats_empty_registry_as_authoritative() -> None:
    """An explicit empty MCP array is not equivalent to an omitted field."""

    state = WarehouseStateTool().run(
        {"data_dir": "data/sample", "include_state": True}
    ).result["state"]
    wes_result = WESTool().run({"state": state, "current_time": 0}).result
    allocation_output = TaskAllocatorTool().run(
        {
            "waves": wes_result["waves"],
            "robots": state["robots"],
            "warehouse_map": state["warehouse_map"],
            "chargers": [],
            "strategies": ["nearest_greedy"],
        }
    )

    assert allocation_output.success is True
    assert {
        plan["metrics"]["mrta_charging_resource_mode"]
        for plan in allocation_output.result["plans"]
    } == {"authoritative_empty_registry"}
    assert not any(
        schedule.get("charging_actions", [])
        for plan in allocation_output.result["plans"]
        for schedule in plan.get("robot_schedules", [])
    )
