"""Regression tests for optimization-plan provenance semantics."""

from hmars.orchestration.optimization_coordinator import (
    _adopted_optimized_plan_id,
)


def test_rejected_round_does_not_set_adopted_optimized_plan_id() -> None:
    trace = {
        "rounds": [
            {"round": 0, "stage": "initial"},
            {"round": 1, "stage": "regeneration", "adopted": False},
        ]
    }

    assert _adopted_optimized_plan_id(trace, {"plan_id": "baseline"}) is None


def test_adopted_round_binds_the_final_optimized_plan_id() -> None:
    trace = {
        "rounds": [
            {"round": 0, "stage": "initial"},
            {"round": 1, "stage": "regeneration", "adopted": True},
        ]
    }

    assert (
        _adopted_optimized_plan_id(
            trace,
            {"plan_id": "baseline__opt_r1_run"},
        )
        == "baseline__opt_r1_run"
    )
