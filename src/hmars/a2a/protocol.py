"""Local A2A protocol validation and routing."""

from __future__ import annotations

from hmars.a2a.message import AgentMessage, create_message
from hmars.a2a.schemas import A2AMessagePayload, A2AValidationResult, AgentCard, EvidenceReference
from hmars.core.enums import MessageType


class A2AProtocol:
    """Validate, register, and locally route A2A messages."""

    def __init__(self, known_agents: dict[str, AgentCard] | None = None):
        """Create protocol with optional known agent cards."""

        self.known_agents = known_agents or {}

    def register_agent(self, agent_card: AgentCard) -> None:
        """Register an agent card."""

        self.known_agents[agent_card.agent_name] = agent_card

    def get_agent(self, agent_name: str) -> AgentCard | None:
        """Return a known agent card."""

        return self.known_agents.get(agent_name)

    def list_agents(self) -> list[AgentCard]:
        """List known agent cards."""

        return list(self.known_agents.values())

    def validate_message(self, message: AgentMessage) -> A2AValidationResult:
        """Validate a local A2A message."""

        errors: list[str] = []
        warnings: list[str] = []
        if not message.from_agent:
            errors.append("from_agent is required")
        if not message.to_agent:
            errors.append("to_agent is required")
        if not isinstance(message.message_type, MessageType):
            errors.append("message_type is invalid")
        if not message.intent:
            errors.append("intent is required")
        if not 0.0 <= message.confidence <= 1.0:
            errors.append("confidence must be between 0 and 1")
        if not message.payload.reason.strip():
            errors.append("payload.reason is required")
        if message.payload.position in {"support", "oppose", "decide"} and not message.payload.plan_id:
            warnings.append("plan_id is recommended for support, oppose, or decide positions")
        if self.known_agents and message.from_agent not in self.known_agents:
            warnings.append(f"unknown from_agent: {message.from_agent}")
        if self.known_agents and message.to_agent not in self.known_agents:
            warnings.append(f"unknown to_agent: {message.to_agent}")
        return A2AValidationResult(valid=not errors, errors=errors, warnings=warnings)

    def route_message(self, message: AgentMessage) -> dict:
        """Return local routing metadata without network transport."""

        validation = self.validate_message(message)
        return {
            "routed": validation.valid,
            "from_agent": message.from_agent,
            "to_agent": message.to_agent,
            "message_type": message.message_type.value,
            "thread_id": message.thread_id,
            "warnings": validation.warnings,
            "errors": validation.errors,
        }

    def create_reply(
        self,
        message: AgentMessage,
        from_agent: str,
        payload: A2AMessagePayload | dict,
        message_type: MessageType = MessageType.RESPONSE,
        evidence: list[EvidenceReference] | None = None,
        confidence: float = 0.0,
    ) -> AgentMessage:
        """Create a reply preserving thread and parent message id."""

        return create_message(
            from_agent=from_agent,
            to_agent=message.from_agent,
            message_type=message_type,
            intent=f"reply_to:{message.intent}",
            payload=payload,
            evidence=evidence,
            confidence=confidence,
            thread_id=message.thread_id,
            parent_message_id=message.message_id,
        )
