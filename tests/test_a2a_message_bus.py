"""Tests for the local A2A message bus."""

from __future__ import annotations

from hmars.a2a.message import create_message
from hmars.a2a.message_bus import A2AMessageBus
from hmars.core.enums import MessageType


def test_a2a_message_bus_publish_query_and_summarize() -> None:
    """Bus should store valid messages and expose query helpers."""

    bus = A2AMessageBus()
    valid = create_message("OrderPriorityAgent", "JudgeAgent", MessageType.SUPPORT, "order_priority", {"reason": "Priority covered.", "position": "support", "plan_id": "p1"})
    invalid = create_message("TrafficSafetyAgent", "JudgeAgent", MessageType.OBJECTION, "traffic_safety", {"reason": "", "position": "oppose"}, confidence=2.0)

    assert bus.publish(valid).valid is True
    assert bus.publish(invalid).valid is False
    assert len(bus.get_messages()) == 1
    assert bus.get_messages_for_agent("JudgeAgent")
    assert bus.get_messages_by_type(MessageType.SUPPORT)
    summary = bus.summarize()
    assert summary["message_count"] == 1
    assert summary["position_counts"]["support"] == 1
