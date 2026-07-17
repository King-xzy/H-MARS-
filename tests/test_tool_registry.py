"""Tests for ToolRegistry registration, execution, and logs."""

from __future__ import annotations

from typing import Any

from hmars.mcp_tools.base_tool import BaseTool
from hmars.mcp_tools.tool_registry import ToolRegistry


class RegistryTestTool(BaseTool):
    """Simple concrete registry test tool."""

    name = "registry_test_tool"
    description = "Return an ok marker."
    input_schema = {"type": "object"}
    output_schema = {"type": "object"}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"ok": True, "value": payload.get("value")}


def test_tool_registry_register_list_schema_and_run(tmp_path) -> None:
    """Registry should expose tool schemas, run tools, and persist call logs."""

    registry = ToolRegistry()
    registry.register(RegistryTestTool())

    tools = registry.list_tools()
    output = registry.run_tool("registry_test_tool", {"value": 7}, context={"request_id": "req-2"})
    schema = registry.get_tool_schema("registry_test_tool")
    log_path = registry.save_logs(str(tmp_path))

    assert len(tools) == 1
    assert schema.name == "registry_test_tool"
    assert output.success is True
    assert output.result["value"] == 7
    assert registry.get_call_logs()
    assert tmp_path.joinpath(log_path.split("\\")[-1]).exists() or tmp_path.joinpath(log_path.split("/")[-1]).exists()


def test_tool_registry_unknown_tool_returns_error() -> None:
    """Unknown tools should produce a failed ToolOutput and a log record."""

    registry = ToolRegistry()
    output = registry.run_tool("missing_tool", {"x": 1})

    assert output.success is False
    assert "not registered" in output.error
    assert registry.get_call_logs()[0].tool_name == "missing_tool"
