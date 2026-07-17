"""Tests for multi-round A2A debate and executable Judge selection."""

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.agents.judge_agent import _select_judged_plan


def _candidate(plan_id: str, score: float, feasible: bool = True) -> dict:
    return {
        "plan_id": plan_id,
        "strategy_name": "test",
        "assignments": [],
        "total_score": score,
        "metrics": {
            "game_total_score": score,
            "game_traffic_safety_score": score,
            "hard_constraint_feasible": feasible,
            "hard_violation_count": 0 if feasible else 2,
        },
    }


def test_debate_creates_analysis_challenge_and_compromise_rounds() -> None:
    """Specialist disagreement should produce structured messages before Judge round."""

    candidates = [_candidate("unsafe", 0.8, False), _candidate("safe", 0.7, True)]
    opinions = [
        {
            "opinion_id": "o1",
            "agent_name": "TrafficSafetyAgent",
            "role": "traffic_safety",
            "plan_id": "unsafe",
            "position": "oppose",
            "objective": "traffic_safety",
            "reason": "Collision risk is unacceptable.",
            "confidence": 0.9,
            "evidence": [],
        }
    ]
    debate = A2ADebateCoordinator().run(candidates[0], candidates, opinions)

    assert debate["round_count"] == 3
    assert {item["payload"]["round_id"] for item in debate["messages"]} == {0, 1, 2}
    assert all(item["payload"]["plan_version"] for item in debate["messages"])
    assert all(item["payload"]["candidate_id"] for item in debate["messages"])
    assert debate["recommended_candidate_id"] == "safe"


def test_judge_selection_cannot_choose_infeasible_candidate_over_feasible_one() -> None:
    """Judge/debate must affect selection without bypassing hard constraints."""

    unsafe = _candidate("unsafe", 0.95, False)
    safe = _candidate("safe", 0.70, True)
    selected, reason = _select_judged_plan(
        [unsafe, safe],
        unsafe,
        "unsafe",
        {"recommended_candidate_id": "safe", "utility_change_by_candidate": {"safe": 0.04}},
    )

    assert selected["plan_id"] == "safe"
    assert "debate" in reason
