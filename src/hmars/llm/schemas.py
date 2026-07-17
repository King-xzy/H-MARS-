"""Pydantic schemas for H-MARS LLM infrastructure."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from hmars.utils.time_utils import utc_now_str


class LLMMessage(BaseModel):
    """One chat-style LLM message."""

    role: str
    content: str
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    """Token and cost usage for an LLM response."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMRequest(BaseModel):
    """Provider-agnostic LLM generation request."""

    request_id: str
    model: str
    messages: list[LLMMessage]
    temperature: float = 0.2
    max_tokens: int = 1024
    response_format: str = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Provider-agnostic LLM generation response."""

    request_id: str
    provider: str
    model: str
    content: str
    success: bool
    error: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    raw_response: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_str)


class StructuredLLMResult(BaseModel):
    """Parsed structured output from an LLM text response."""

    success: bool
    data: dict[str, Any] | None = None
    raw_text: str
    error: str | None = None
    repaired: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMTraceRecord(BaseModel):
    """Compact trace record for one LLM call."""

    trace_id: str
    request_id: str
    provider: str
    model: str
    prompt_summary: dict[str, Any]
    response_summary: dict[str, Any]
    success: bool
    error: str | None = None
    timestamp: str
    duration_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
