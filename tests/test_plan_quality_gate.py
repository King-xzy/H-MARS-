"""Tests for plan quality gate."""

from hmars.orchestration.plan_quality_gate import PlanQualityGate


def test_quality_gate_marks_low_score_as_poor() -> None:
    plan = {"plan_id": "p1", "assignments": [], "total_score": 0.55, "metrics": {"game_total_score": 0.55}}

    result = PlanQualityGate().evaluate(plan, [plan])

    assert result["quality_level"] == "poor"
    assert result["should_optimize"] is True
    assert result["accepted"] is False


def test_quality_gate_rejects_critical_rule_violation() -> None:
    plan = {
        "plan_id": "p2",
        "assignments": [{"task_id": "t1"}],
        "metrics": {"game_total_score": 0.8, "rule_critical_violation_count": 1},
    }

    result = PlanQualityGate().evaluate(plan, [plan])

    assert result["quality_level"] == "rejected"
    assert result["should_simulate"] is False
    assert result["manual_review_required"] is True
