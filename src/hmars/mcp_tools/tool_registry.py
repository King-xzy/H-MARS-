"""Registry for H-MARS MCP-style tools."""

from __future__ import annotations

import uuid

from hmars.mcp_tools.base_tool import BaseTool
from hmars.mcp_tools.schemas import ToolCallLog, ToolOutput, ToolSchema
from hmars.mcp_tools.serialization import save_tool_logs, summarize_payload
from hmars.utils.time_utils import utc_now_str


class ToolRegistry:
    """Register, discover, run, and trace MCP-style tools."""

    def __init__(self):
        """Create an empty registry."""

        self._tools: dict[str, BaseTool] = {}
        self._call_logs: list[ToolCallLog] = []

    def register(self, tool: BaseTool) -> None:
        """Register a tool by unique name."""

        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Remove a registered tool."""

        self._tools.pop(name, None)

    def get_tool(self, name: str) -> BaseTool:
        """Return a registered tool or raise a clear error."""

        if name not in self._tools:
            raise KeyError(f"Tool not registered: {name}")
        return self._tools[name]

    def list_tools(self) -> list[ToolSchema]:
        """List schemas for registered tools."""

        return [tool.get_schema() for tool in self._tools.values()]

    def get_tool_schema(self, name: str) -> ToolSchema:
        """Return one tool schema."""

        return self.get_tool(name).get_schema()

    def run_tool(self, name: str, payload: dict, context: dict | None = None) -> ToolOutput:
        """Run a registered tool and append a call log."""

        context = context or {}
        if name not in self._tools:
            output = ToolOutput(
                tool_name=name,
                success=False,
                result=None,
                error=f"Tool not registered: {name}",
                metadata={},
                request_id=context.get("request_id"),
                timestamp=utc_now_str(),
            )
        else:
            output = self._tools[name].run(payload, context)
        self._call_logs.append(
            ToolCallLog(
                call_id=str(uuid.uuid4()),
                tool_name=name,
                input_summary=summarize_payload(payload),
                output_summary=summarize_payload(output.result or {"error": output.error}),
                success=output.success,
                error_message=output.error,
                timestamp=output.timestamp,
                duration_ms=output.metadata.get("duration_ms"),
            )
        )
        return output

    def get_call_logs(self) -> list[ToolCallLog]:
        """Return collected tool call logs."""

        return list(self._call_logs)

    def save_logs(self, output_dir: str = "outputs/agent_traces") -> str:
        """Save collected tool call logs."""

        return save_tool_logs(self._call_logs, output_dir=output_dir)


def create_default_registry(data_dir: str = "data/sample") -> ToolRegistry:
    """Create registry with all default H-MARS algorithm tools."""

    from hmars.mcp_tools.charging_scheduler_tool import ChargingSchedulerTool
    from hmars.mcp_tools.game_scoring_tool import GameScoringTool
    from hmars.mcp_tools.path_planner_tool import PathPlannerTool
    from hmars.mcp_tools.rule_rag_tool import RuleRAGTool
    from hmars.mcp_tools.task_allocator_tool import TaskAllocatorTool
    from hmars.mcp_tools.traffic_analysis_tool import TrafficAnalysisTool
    from hmars.mcp_tools.warehouse_state_tool import WarehouseStateTool
    from hmars.mcp_tools.wes_tool import WESTool

    registry = ToolRegistry()
    registry.register(WarehouseStateTool(default_data_dir=data_dir))
    registry.register(WESTool())
    registry.register(TaskAllocatorTool())
    registry.register(PathPlannerTool())
    registry.register(TrafficAnalysisTool())
    registry.register(ChargingSchedulerTool())
    registry.register(RuleRAGTool())
    registry.register(GameScoringTool())
    return registry
