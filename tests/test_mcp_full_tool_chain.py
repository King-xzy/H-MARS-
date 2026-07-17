"""Tests for the full MCP-style scheduling tool chain."""

from __future__ import annotations

from pathlib import Path

from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry


def test_full_tool_chain_returns_best_plan_and_logs() -> None:
    """Default registry should complete the full scheduling chain."""

    registry = create_default_registry("data/sample")
    result = ToolChainRunner(registry).run_full_scheduling_chain(
        data_dir="data/sample",
        deep_evaluation_top_k=3,
    )

    assert result["success"] is True
    assert result["best_plan"]
    assert result["summary"]["best_plan_id"]
    assert result["summary"]["best_score"] >= 0
    assert Path(result["tool_log_path"]).exists()
