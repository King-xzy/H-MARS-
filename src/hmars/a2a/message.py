"""A2A AgentMessage model and creation helper."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field

from hmars.a2a.schemas import A2AMessagePayload, EvidenceReference
from hmars.core.enums import AgentRole, MessageType
from hmars.utils.time_utils import utc_now_str


class AgentMessage(BaseModel):
    """Structured local Agent-to-Agent message."""

    message_id: str
    thread_id: str | None = None
    from_agent: str
    to_agent: str
    from_role: AgentRole | None = None
    to_role: AgentRole | None = None
    message_type: MessageType
    intent: str
    payload: A2AMessagePayload
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = 0.0
    timestamp: str
    parent_message_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_message(
    from_agent: str,
    to_agent: str,
    message_type: MessageType,
    intent: str,
    payload: A2AMessagePayload | dict[str, Any],
    evidence: list[EvidenceReference] | None = None,
    confidence: float = 0.0,
    thread_id: str | None = None,
    parent_message_id: str | None = None,
    from_role: AgentRole | None = None,
    to_role: AgentRole | None = None,
    metadata: dict[str, Any] | None = None,
) -> AgentMessage:
    """Create an AgentMessage with generated id and timestamp."""

    payload_model = payload if isinstance(payload, A2AMessagePayload) else A2AMessagePayload(**payload)
    return AgentMessage(
        message_id=str(uuid.uuid4()),
        thread_id=thread_id,
        from_agent=from_agent,
        to_agent=to_agent,
        from_role=from_role,
        to_role=to_role,
        message_type=message_type,
        intent=intent,
        payload=payload_model,
        evidence=evidence or [],
        confidence=confidence,
        timestamp=utc_now_str(),
        parent_message_id=parent_message_id,
        metadata=metadata or {},
    )
