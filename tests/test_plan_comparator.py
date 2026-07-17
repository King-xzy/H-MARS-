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
