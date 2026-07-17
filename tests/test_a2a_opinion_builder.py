"""Tests for deterministic A2A opinion building."""

from __future__ import annotations

from hmars.a2a.opinion_builder import OpinionBuilder
from hmars.core.models import ScheduleAssignment, SchedulePlan


def _plan(traffic: float = 0.0, energy: float = 0.0) -> SchedulePlan:
    return SchedulePlan(
        plan_id="plan-a2a",
        strategy_name="test",
        assignments=[ScheduleAssignment(task_id="task-1", order_id="order-1", robot_id="robot-1")],
        metrics={
            "assigned_task_count": 1,
            "traffic_conflict_count": traffic,
            "traffic_severity_score": traffic * 2,
            "deadlock_risk_count": 0,
            "energy_risk_score": energy,
            "energy_low_battery_robot_count": 1 if energy else 0,
            "queue_for_charging_count": 1 if energy else 0,
            "game_total_score": 0.7,
        },
    )


def test_opinion_builder_generates_specialized_opinions_and_messages() -> None:
    """OpinionBuilder should derive positions from plan metrics."""

    builder = OpinionBuilder()
    traffic = builder.build_traffic_safety_opinion(_plan(traffic=4))
    charging = builder.build_charging_resource_opinion(_plan(energy=5))
    judge = builder.build_judge_decision_opinion(_plan(), {"best_plan_id": "plan-a2a", "best_score": 0.7, "best_strategy": "test"})
    messages = builder.opinions_to_messages([traffic, charging, judge], thread_id="thread-1")

    assert traffic.position == "oppose"
    assert charging.position == "suggest"
    assert judge.position == "decide"
    assert len(messages) == 3
    assert all(message.message_id for message in messages)
