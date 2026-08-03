"""Tests for plan comparison."""

from hmars.algorithms.plan_comparator import PlanComparator
from conftest import make_game_test_plan


def test_plan_comparator_ranks_and_explains() -> None:
    """PlanComparator should rank plans by game score."""

    result = PlanComparator().compare([make_game_test_plan("best"), make_game_test_plan("bad", traffic=10, energy=10)])
    scores = [item["total_score"] for item in result.ranked_plans]

    assert result.best_plan_id
    assert scores == sorted(scores, reverse=True)
    assert result.decision_reason


def test_plan_comparator_treats_missing_feasibility_as_infeasible() -> None:
    """Unknown feasibility must never be silently promoted to feasible."""

    unknown = make_game_test_plan("unknown")
    explicit = make_game_test_plan("explicit", traffic=1)
    explicit.metrics["hard_constraint_feasible"] = True

    result = PlanComparator().compare([unknown, explicit])
    ranked = {item["plan_id"]: item for item in result.ranked_plans}

    assert result.best_plan_id == "explicit"
    assert ranked["unknown"]["feasible"] is False
    assert result.comparison_summary["feasible_plan_count"] == 1
