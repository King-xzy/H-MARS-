"""Base class for H-MARS MCP-style algorithm tools."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from hmars.mcp_tools.schemas import ToolOutput, ToolSchema
from hmars.mcp_tools.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


class BaseTool(ABC):
    """Base wrapper that standardizes schema, errors, timing, and output shape."""

    name: str = "base_tool"
    description: str = "Base H-MARS tool."
    version: str = "0.1.0"
    tags: list[str] = []
    input_schema: dict[str, Any] = {}
    output_schema: dict[str, Any] = {}

    def get_schema(self) -> ToolSchema:
        """Return public tool schema metadata."""

        return ToolSchema(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            version=self.version,
            tags=list(self.tags),
        )

    def run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> ToolOutput:
        """Run the tool with exception capture and structured output."""

        context = context or {}
        request_id = context.get("request_id")
        started = time.perf_counter()
        try:
            result = self._run(payload, context)
            duration_ms = (time.perf_counter() - started) * 1000
            return ToolOutput(
                tool_name=self.name,
                success=True,
                result=to_jsonable(result),
                metadata={"duration_ms": round(duration_ms, 4), "version": self.version},
                request_id=request_id,
                timestamp=utc_now_str(),
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            return ToolOutput(
                tool_name=self.name,
                success=False,
                result=None,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"duration_ms": round(duration_ms, 4), "version": self.version},
                request_id=request_id,
                timestamp=utc_now_str(),
            )

    @abstractmethod
    def _run(self, payload: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Implement tool-specific logic in subclasses."""
