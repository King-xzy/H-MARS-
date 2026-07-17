"""Workflow-level tests for MCP ToolRegistry orchestration."""

from __future__ import annotations

from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry


def test_tool_chain_invokes_expected_tools() -> None:
    """ToolChainRunner should invoke the full algorithm wrapper sequence."""

    registry = create_default_registry("data/sample")
    result = ToolChainRunner(registry).run_full_scheduling_chain("data/sample", deep_evaluation_top_k=2)
    tool_names = [log.tool_name for log in registry.get_call_logs()]

    assert result["success"] is True
    assert len(registry.get_call_logs()) >= 5
    assert "game_scoring_tool" in tool_names
    assert result["summary"]["best_plan_id"]
