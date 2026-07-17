"""Tests that all LangGraph agents use the unified LLM path."""

from __future__ import annotations

from hmars.a2a import A2AMessageBus
from hmars.agents import (
    ChargingResourceAgent,
    OrderPriorityAgent,
    RobotResourceAgent,
    RuleRAGAgent,
    TrafficSafetyAgent,
)
from hmars.agents.base_agent import BaseAgent
from hmars.llm import AgentLLMService
from hmars.llm.schemas import LLMResponse
from hmars.utils.time_utils import utc_now_str


def _state() -> dict:
    return {
        "best_plan": {
            "plan_id": "p1",
            "strategy_name": "test",
            "assignments": [{"task_id": "t1", "order_id": "o1", "robot_id": "r1", "path": None, "score": 1.0}],
            "total_score": 1.0,
            "metrics": {
                "assigned_task_count": 1,
                "traffic_conflict_count": 4,
                "traffic_severity_score": 6,
                "energy_risk_score": 9,
                "rule_violation_count": 2,
                "rule_critical_violation_count": 1,
                "rule_compliance_score": 0.2,
            },
            "violations": ["critical rule"],
        },
        "tasks": [
            {
                "task_id": "t1",
                "order_id": "o1",
                "pickup_location": {"x": 0, "y": 0},
                "delivery_location": {"x": 1, "y": 1},
                "required_payload": 1.0,
                "priority": 5,
                "deadline": 10,
            }
        ],
        "rule_summary": {"violations": ["critical rule"]},
        "agent_llm_sources": {},
    }


def test_specialist_agents_call_base_llm_and_write_metadata(monkeypatch):
    calls = []

    def fake_call(self, prompt_name, variables, response_format="text", metadata=None):
        calls.append((self.agent_name, prompt_name))
        return LLMResponse(
            request_id=f"req_{self.agent_name}",
            provider="mock",
            model="mock-llm",
            content='{"agent_name":"x","position":"support","reason":"llm reason","recommendations":["go"]}',
            success=True,
            timestamp=utc_now_str(),
        )

    monkeypatch.setattr(BaseAgent, "call_llm", fake_call)
    state = _state()
    agents = [
        OrderPriorityAgent(AgentLLMService(), A2AMessageBus()),
        RobotResourceAgent(AgentLLMService(), A2AMessageBus()),
        TrafficSafetyAgent(AgentLLMService(), A2AMessageBus()),
        ChargingResourceAgent(AgentLLMService(), A2AMessageBus()),
        RuleRAGAgent(AgentLLMService(), A2AMessageBus()),
    ]
    fields = [
        "order_priority_llm_analysis",
        "robot_resource_llm_analysis",
        "traffic_safety_llm_analysis",
        "charging_resource_llm_analysis",
        "rule_rag_llm_analysis",
    ]
    for agent in agents:
        opinion = agent.build_opinion(state)
        assert opinion.metadata["llm_used"] is True
        assert opinion.metadata["llm_source"] == "mock_fallback"
    assert {name for name, _ in calls} == {agent.agent_name for agent in agents}
    for field in fields:
        assert state[field]["llm_success"] is True
