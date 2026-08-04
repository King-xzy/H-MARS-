"""Regression tests for final-plan/Judge evidence lineage."""

from copy import deepcopy

from hmars.orchestration.plan_explanation import build_final_plan_explanation


def test_final_explanation_separates_llm_guard_and_optimized_plan_ids() -> None:
    state = {
        "run_id": "run-lineage",
        "best_plan": {
            "plan_id": "auction__opt_r1",
            "strategy_name": "auction_based",
            "metrics": {"game_total_score": 0.71},
        },
        "judge_decision": {
            "llm_selected_plan_id": "nearest",
            "selected_plan_id": "auction",
            "reason": "The model requested nearest.",
            "selection_reason": "Feasibility guard selected auction.",
        },
        "optimization_trace": {
            "final_plan_id": "auction__opt_r1",
            "stopped_reason": "max_optimization_rounds_reached",
            "rounds": [{"round": 0}, {"round": 1, "adopted": True}],
        },
        "plan_quality_gate": {},
    }
    before = deepcopy(state)

    explanation = build_final_plan_explanation(state)

    assert state == before
    assert explanation["plan_id"] == "auction__opt_r1"
    assert explanation["judge_requested_plan_id"] == "nearest"
    assert explanation["judge_selected_plan_id"] == "auction"
    assert explanation["final_optimized_plan_id"] == "auction__opt_r1"
    assert explanation["judge_llm_reason"] == "The model requested nearest."
    assert explanation["feasibility_guard_applied"] is True
    assert explanation["final_plan_is_judge_candidate"] is False
    assert explanation["why_selected"].startswith(
        "Feasibility guard selected auction."
    )
    assert "auction__opt_r1" in explanation["why_selected"]
    assert "The model requested nearest" not in explanation["why_selected"]


def test_final_explanation_keeps_legacy_reason_when_ids_match() -> None:
    explanation = build_final_plan_explanation(
        {
            "best_plan": {
                "plan_id": "same-plan",
                "strategy_name": "test",
                "metrics": {},
            },
            "judge_decision": {
                "llm_selected_plan_id": "same-plan",
                "selected_plan_id": "same-plan",
                "reason": "Model reason for the same candidate.",
            },
        }
    )

    assert explanation["why_selected"] == "Model reason for the same candidate."
    assert explanation["feasibility_guard_applied"] is False
    assert explanation["final_plan_is_judge_candidate"] is True
