"""Tests for A2A AgentMessage creation."""

from __future__ import annotations

import json

from hmars.a2a.message import create_message
from hmars.a2a.schemas import A2AMessagePayload
from hmars.a2a.serialization import to_jsonable
from hmars.core.enums import MessageType


def test_create_message_generates_id_and_payload_model() -> None:
    """create_message should generate ids and coerce dict payloads."""

    message = create_message(
        from_agent="TrafficSafetyAgent",
        to_agent="JudgeAgent",
        message_type=MessageType.SUPPORT,
        intent="traffic_safety",
        payload={"reason": "No traffic conflicts.", "position": "support", "plan_id": "plan-1"},
        confidence=0.8,
    )

    assert message.message_id
    assert isinstance(message.payload, A2AMessagePayload)
    assert message.confidence == 0.8
    json.dumps(to_jsonable(message), ensure_ascii=False)
