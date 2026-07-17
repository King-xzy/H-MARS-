"""Pydantic schemas for H-MARS local A2A communication."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from hmars.core.enums import AgentRole


class AgentCapability(BaseModel):
    """Capability advertised by an H-MARS agent."""

    name: str
    description: str
    input_types: list[str] = Field(default_factory=list)
    output_types: list[str] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentCard(BaseModel):
    """Discoverable agent profile for local A2A routing."""

    agent_name: str
    role: AgentRole
    description: str
    capabilities: list[AgentCapability] = Field(default_factory=list)
    version: str = "0.1.0"
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceReference(BaseModel):
    """Small reference to a tool, plan, score, metric, or external evidence source."""

    evidence_id: str
    source_type: str
    source_name: str
    reference_id: str | None = None
    plan_id: str | None = None
    tool_name: str | None = None
    metric_names: list[str] = Field(default_factory=list)
    content: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0


class A2AMessagePayload(BaseModel):
    """Structured payload carried by an AgentMessage."""

    objective: str | None = None
    plan_id: str | None = None
    position: str | None = None
    reason: str
    recommendation: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    risks: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    round_id: int = 0
    plan_version: str | None = None
    candidate_id: str | None = None
    argument: str | None = None
    utility_change: float = 0.0


class A2AValidationResult(BaseModel):
    """Validation result for one A2A message."""

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
