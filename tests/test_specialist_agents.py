"""Tests for specialist agents."""

from hmars.a2a import A2AMessageBus
from hmars.agents import ChargingResourceAgent, OrderPriorityAgent, RobotResourceAgent, RuleRAGAgent, TrafficSafetyAgent
from hmars.core.models import ScheduleAssignment, SchedulePlan
from hmars.llm import AgentLLMService


def _state(traffic=0, energy=0, rules=0):
    plan = SchedulePlan(
        plan_id="p-special",
        strategy_name="test",
        assignments=[ScheduleAssignment(task_id="t1", order_id="o1", robot_id="r1")],
        metrics={
            "assigned_task_count": 1,
            "traffic_conflict_count": traffic,
            "traffic_severity_score": traffic * 2,
            "energy_risk_score": energy,
            "energy_low_battery_robot_count": 1 if energy else 0,
            "rule_violation_count": rules,
            "rule_critical_violation_count": 1 if rules > 2 else 0,
            "rule_compliance_score": 1.0 if rules == 0 else 0.5,
        },
    )
    return {"best_plan": plan.model_dump(mode="json"), "tasks": [], "rule_summary": {}}


def test_specialist_agents_generate_opinions_and_messages() -> None:
    """Specialists should generate structured opinions."""

    service = AgentLLMService()
    bus = A2AMessageBus()
    agents = [
        OrderPriorityAgent(service, bus),
        RobotResourceAgent(service, bus),
        TrafficSafetyAgent(service, bus),
        ChargingResourceAgent(service, bus),
        RuleRAGAgent(service, bus),
    ]
    positions = [agent.build_opinion(_state(traffic=4, energy=5, rules=3)).position for agent in agents]

    assert "oppose" in positions
    for agent in agents:
        updated = agent.run(_state(traffic=4, energy=5, rules=3))
        assert updated["a2a_messages"]
