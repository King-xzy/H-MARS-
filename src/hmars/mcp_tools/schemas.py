"""Pydantic schemas for H-MARS MCP-style tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolSchema(BaseModel):
    """Public schema metadata for one tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    version: str = "0.1.0"
    tags: list[str] = Field(default_factory=list)


class ToolInput(BaseModel):
    """Standard tool invocation input."""

    tool_name: str
    payload: dict[str, Any]
    context: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class ToolOutput(BaseModel):
    """Standard tool invocation output."""

    tool_name: str
    success: bool
    result: dict[str, Any] | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    timestamp: str


class ToolCallLog(BaseModel):
    """Compact tool call trace record."""

    call_id: str
    tool_name: str
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    success: bool
    error_message: str | None = None
    timestamp: str
    duration_ms: float | None = None
