"""Tests for RuleRAGTool in MCP chain."""

from hmars.mcp_tools.tool_registry import create_default_registry


def test_mcp_rule_rag_tool_composes_with_previous_tools() -> None:
    """Default registry should include and run rule_rag_tool."""

    registry = create_default_registry("data/sample")
    assert any(schema.name == "rule_rag_tool" for schema in registry.list_tools())

    state_result = registry.run_tool("warehouse_state_tool", {"data_dir": "data/sample", "include_state": True})
    wes_result = registry.run_tool("wes_tool", {"state": state_result.result["state"], "current_time": 0})
    allocation_result = registry.run_tool(
        "task_allocator_tool",
        {
            "waves": wes_result.result["waves"],
            "robots": state_result.result["state"]["robots"],
            "warehouse_map": state_result.result["state"]["warehouse_map"],
        },
    )
    path_result = registry.run_tool(
        "path_planner_tool",
        {
            "plans": allocation_result.result["plans"][:1],
            "robots": state_result.result["state"]["robots"],
            "tasks": wes_result.result["tasks"],
            "warehouse_map": state_result.result["state"]["warehouse_map"],
        },
    )
    traffic_result = registry.run_tool(
        "traffic_analysis_tool",
        {"plans": path_result.result["path_planned_plans"], "state": state_result.result["state"], "tasks": wes_result.result["tasks"]},
    )
    charging_result = registry.run_tool(
        "charging_scheduler_tool",
        {"plans": traffic_result.result["analyzed_plans"], "state": state_result.result["state"], "tasks": wes_result.result["tasks"]},
    )
    rule_output = registry.run_tool(
        "rule_rag_tool",
        {"plans": charging_result.result["analyzed_plans"], "state": state_result.result["state"], "tasks": wes_result.result["tasks"]},
    )

    assert rule_output.success is True
    assert rule_output.result["summary"]["checked_plan_count"] > 0
