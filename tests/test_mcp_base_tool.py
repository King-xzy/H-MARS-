"""Tests for MCP-style BaseTool behavior."""

from __future__ import annotations

from typing import Any

from hmars.mcp_tools.base_tool import BaseTool
from hmars.mcp_tools.schemas import ToolOutput, ToolSchema


class EchoTool(BaseTool):
    """Small concrete tool for BaseTool tests."""

    name = "echo_tool"
    description = "Echo payload for tests."
    input_schema = {"type": "object"}
    output_schema = {"type": "object"}

    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        if payload.get("fail"):
            raise ValueError("requested failure")
        return {"payload": payload, "context_seen": bool(context)}


def test_base_tool_success_returns_tool_output() -> None:
    """Successful tool calls should be wrapped in ToolOutput."""

    output = EchoTool().run({"value": 42}, context={"request_id": "req-1"})

    assert isinstance(output, ToolOutput)
    assert output.success is True
    assert output.tool_name == "echo_tool"
    assert output.result["payload"]["value"] == 42
    assert output.request_id == "req-1"
    assert output.metadata["duration_ms"] >= 0


def test_base_tool_exception_returns_failed_output() -> None:
    """Tool exceptions should be captured instead of escaping."""

    output = EchoTool().run({"fail": True})

    assert output.success is False
    assert output.result is None
    assert "ValueError" in output.error


def test_base_tool_schema() -> None:
    """BaseTool.get_schema should expose schema metadata."""

    schema = EchoTool().get_schema()

    assert isinstance(schema, ToolSchema)
    assert schema.name == "echo_tool"
    assert schema.input_schema["type"] == "object"
