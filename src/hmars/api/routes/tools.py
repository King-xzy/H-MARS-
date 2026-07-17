"""MCP tool discovery routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from hmars.api.schemas import ToolListResponse
from hmars.mcp_tools.tool_registry import create_default_registry

router = APIRouter(prefix="/api/v1/tools", tags=["tools"])


@router.get("", response_model=ToolListResponse)
def list_tools() -> ToolListResponse:
    """Return registered MCP tool schemas."""

    registry = create_default_registry()
    tools = [schema.model_dump(mode="json") for schema in registry.list_tools()]
    return ToolListResponse(tool_count=len(tools), tools=tools)


@router.get("/{tool_name}")
def get_tool(tool_name: str) -> dict:
    """Return one MCP tool schema."""

    registry = create_default_registry()
    try:
        return registry.get_tool_schema(tool_name).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Tool not found: {tool_name}") from exc
