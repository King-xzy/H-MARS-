"""Tests for A2A base schemas."""

from __future__ import annotations

import json

from hmars.a2a.schemas import A2AMessagePayload, AgentCapability, AgentCard, EvidenceReference
from hmars.a2a.serialization import to_jsonable
from hmars.core.enums import AgentRole


def test_a2a_schema_models_are_jsonable() -> None:
    """Agent cards, capabilities, evidence, and payloads should serialize."""

    capability = AgentCapability(
        name="traffic_review",
        description="Review traffic safety",
        input_types=["SchedulePlan"],
        output_types=["A2AAgentOpinion"],
        tool_names=["traffic_analysis_tool"],
    )
    card = AgentCard(
        agent_name="TrafficSafetyAgent",
        role=AgentRole.TRAFFIC_SAFETY,
        description="Reviews traffic risk.",
        capabilities=[capability],
    )
    evidence = EvidenceReference(
        evidence_id="ev-1",
        source_type="schedule_plan",
        source_name="SchedulePlan",
        plan_id="plan-1",
        content={"traffic_conflict_count": 0},
    )
    payload = A2AMessagePayload(reason="Traffic risk is acceptable.", position="support")

    assert card.agent_name == "TrafficSafetyAgent"
    assert capability.tool_names == ["traffic_analysis_tool"]
    assert payload.position == "support"
    json.dumps(to_jsonable(evidence), ensure_ascii=False)
