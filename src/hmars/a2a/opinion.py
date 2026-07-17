"""Enhanced A2A agent opinion model."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field

from hmars.a2a.message import AgentMessage
from hmars.a2a.schemas import EvidenceReference
from hmars.core.enums import AgentRole


class A2AAgentOpinion(BaseModel):
    """Structured opinion emitted by an agent for local A2A collaboration."""

    opinion_id: str
    agent_name: str
    role: AgentRole
    plan_id: str | None = None
    position: str
    objective: str
    reason: str
    recommendation: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = 0.0
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    round_id: int = 0
    plan_version: str | None = None
    candidate_id: str | None = None
    utility_change: float = 0.0


def opinion_from_message(message: AgentMessage) -> A2AAgentOpinion:
    """Convert an AgentMessage into an A2AAgentOpinion."""

    return A2AAgentOpinion(
        opinion_id=str(uuid.uuid4()),
        agent_name=message.from_agent,
        role=message.from_role or AgentRole.REPORT,
        plan_id=message.payload.plan_id,
        position=message.payload.position or "neutral",
        objective=message.payload.objective or message.intent,
        reason=message.payload.reason,
        recommendation=message.payload.recommendation,
        evidence=message.evidence,
        confidence=message.confidence,
        strengths=message.payload.strengths,
        weaknesses=message.payload.weaknesses,
        risks=message.payload.risks,
        metadata=message.payload.metadata,
    )
