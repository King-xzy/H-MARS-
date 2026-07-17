"""Tests for local A2A protocol validation and replies."""

from __future__ import annotations

from hmars.a2a.message import create_message
from hmars.a2a.protocol import A2AProtocol
from hmars.a2a.schemas import A2AMessagePayload, AgentCard
from hmars.core.enums import AgentRole, MessageType


def test_a2a_protocol_register_validate_and_reply() -> None:
    """Protocol should register agents, validate messages, and create replies."""

    protocol = A2AProtocol()
    protocol.register_agent(AgentCard(agent_name="TrafficSafetyAgent", role=AgentRole.TRAFFIC_SAFETY, description="Traffic.", capabilities=[]))
    protocol.register_agent(AgentCard(agent_name="JudgeAgent", role=AgentRole.JUDGE, description="Judge.", capabilities=[]))
    message = create_message(
        "TrafficSafetyAgent",
        "JudgeAgent",
        MessageType.SUPPORT,
        "traffic_safety",
        {"reason": "Traffic is safe.", "position": "support", "plan_id": "plan-1"},
        confidence=0.7,
    )

    validation = protocol.validate_message(message)
    reply = protocol.create_reply(message, "JudgeAgent", A2AMessagePayload(reason="Acknowledged."))

    assert validation.valid is True
    assert protocol.get_agent("JudgeAgent")
    assert reply.parent_message_id == message.message_id


def test_a2a_protocol_invalid_confidence_and_empty_reason() -> None:
    """Invalid confidence and empty reasons should fail validation."""

    protocol = A2AProtocol()
    message = create_message(
        "A",
        "B",
        MessageType.REPORT,
        "report",
        {"reason": "", "position": "report"},
        confidence=1.5,
    )
    validation = protocol.validate_message(message)

    assert validation.valid is False
    assert any("confidence" in error for error in validation.errors)
    assert any("reason" in error for error in validation.errors)
