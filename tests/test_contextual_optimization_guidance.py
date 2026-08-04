"""Truthfulness tests for evidence-conditioned optimization guidance."""

from __future__ import annotations

from hmars.agents.candidate_evaluation import (
    default_guidance,
    evaluate_candidate_plans,
)
from hmars.orchestration.optimization_directive import (
    ContextualParameterValidator,
    OptimizationDirective,
    ParameterValidator,
)
from hmars.orchestration.optimization_loop import _optimization_profile


def _directive(
    *,
    target: str,
    parameter: str,
    operation: str = "increase",
    value: float = 1.0,
    plan_id: str = "candidate",
    expected_effect: str = "",
) -> OptimizationDirective:
    return OptimizationDirective(
        agent="TestAgent",
        target=target,
        parameter=parameter,
        operation=operation,
        value=value,
        reason="Observed evidence requires a bounded intervention.",
        evidence={"selected_plan_id": plan_id},
        confidence=0.8,
        expected_effect=expected_effect,
    )


def _apply(
    directive: OptimizationDirective,
    parameters: dict[str, float],
    candidate: dict,
) -> dict:
    numeric = ParameterValidator().apply([directive], parameters)
    return ContextualParameterValidator().apply(
        numeric,
        parameters,
        {
            "candidate_plans": [candidate],
            "current_plan": candidate,
            "current_plan_id": candidate["plan_id"],
        },
    )


def test_zero_observed_traffic_risk_rejects_detector_parameter() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {"traffic_conflict_count": 0},
    }

    result = _apply(
        _directive(
            target="traffic",
            parameter="critical_conflict_threshold",
            operation="decrease",
            value=1,
        ),
        {"traffic.critical_conflict_threshold": 3.0},
        candidate,
    )

    assert result["accepted"] == []
    row = result["rejected"][0]
    assert row["rejected_reason"] == "risk_not_triggered:no_traffic_conflict"
    assert row["capability_type"] == "risk_classification"
    assert row["consumed_by"] == ["TrafficService"]
    assert row["applicability"] == "rejected"


def test_llm_evidence_cannot_override_authoritative_traffic_metric() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {"traffic_conflict_count": 0},
    }
    directive = OptimizationDirective(
        agent="LLMOptimizationAdvisor",
        target="traffic",
        parameter="critical_conflict_threshold",
        operation="decrease",
        value=1,
        reason="Self-reported conflict evidence must not override the plan.",
        evidence={
            "selected_plan_id": "candidate",
            "traffic_conflict_count": 3,
        },
        confidence=0.8,
    )

    result = _apply(
        directive,
        {"traffic.critical_conflict_threshold": 3.0},
        candidate,
    )

    assert result["accepted"] == []
    row = result["rejected"][0]
    assert row["evidence_metric_conflicts"] == ["traffic_conflict_count"]
    assert row["rejected_reason"] == (
        "evidence_conflict_with_authoritative_metrics:traffic_conflict_count"
    )


def test_missing_system_risk_metric_fails_closed() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {},
    }

    result = _apply(
        _directive(
            target="traffic",
            parameter="critical_conflict_threshold",
            operation="decrease",
            value=1,
        ),
        {"traffic.critical_conflict_threshold": 3.0},
        candidate,
    )

    assert result["accepted"] == []
    assert result["rejected"][0]["rejected_reason"] == (
        "missing_authoritative_risk_metric:traffic_conflict"
    )


def test_directive_cannot_redirect_patch_to_different_candidate() -> None:
    candidate = {
        "plan_id": "executed-candidate",
        "strategy_name": "game_balanced",
        "metrics": {"traffic_conflict_count": 3},
    }
    directive = OptimizationDirective(
        agent="LLMOptimizationAdvisor",
        target="traffic",
        parameter="critical_conflict_threshold",
        operation="decrease",
        value=1,
        reason="The requested target is not the executed candidate.",
        evidence={"selected_plan_id": "different-candidate"},
        confidence=0.8,
    )

    result = _apply(
        directive,
        {"traffic.critical_conflict_threshold": 3.0},
        candidate,
    )

    assert result["accepted"] == []
    row = result["rejected"][0]
    assert row["requested_target_plan_id"] == "different-candidate"
    assert row["execution_target_plan_id"] == "executed-candidate"
    assert row["rejected_reason"] == (
        "directive_target_plan_mismatch:"
        "different-candidate->executed-candidate"
    )


def test_zero_path_failure_rejects_mapf_search_horizon_change() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {
            "path_failed_count": 0,
            "terminal_egress_failed_count": 0,
        },
    }

    result = _apply(
        _directive(target="mapf", parameter="max_time", value=100),
        {"mapf.max_time": 200.0},
        candidate,
    )

    assert result["accepted"] == []
    assert (
        result["rejected"][0]["rejected_reason"]
        == "risk_not_triggered:no_path_failure"
    )


def test_reserve_validator_cannot_claim_to_insert_charging_action() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {"energy_low_battery_robot_count": 2},
    }

    result = _apply(
        _directive(
            target="charging",
            parameter="reserve_battery",
            value=5,
            expected_effect="Insert a charging action before battery exhaustion.",
        ),
        {"charging.reserve_battery": 10.0},
        candidate,
    )

    assert result["accepted"] == []
    row = result["rejected"][0]
    assert row["expected_effect_supported"] is False
    assert (
        row["rejected_reason"]
        == "capability_mismatch:validation_parameter_cannot_insert_charge"
    )


def test_game_balanced_load_parameter_is_rejected_for_ortools_target() -> None:
    candidate = {
        "plan_id": "ortools-candidate",
        "strategy_name": "ortools_cp_sat",
        "metrics": {"game_load_balance_score": 0.6},
    }

    result = _apply(
        _directive(
            target="mrta",
            parameter="global_load_penalty",
            value=0.01,
            plan_id="ortools-candidate",
        ),
        {"mrta.global_load_penalty": 0.015},
        candidate,
    )

    assert result["accepted"] == []
    assert (
        result["rejected"][0]["rejected_reason"]
        == "not_consumed_by_target_strategy:ortools_cp_sat"
    )


def test_numeric_rejection_still_records_parameter_capability() -> None:
    candidate = {
        "plan_id": "candidate",
        "strategy_name": "game_balanced",
        "metrics": {"traffic_conflict_count": 3},
    }

    result = _apply(
        _directive(
            target="traffic",
            parameter="critical_conflict_threshold",
            operation="increase",
            value=100,
        ),
        {"traffic.critical_conflict_threshold": 3.0},
        candidate,
    )

    row = result["rejected"][0]
    assert row["rejected_reason"].startswith("outside_safe_range")
    assert row["canonical_parameter"] == "traffic.critical_conflict_threshold"
    assert row["capability_type"] == "risk_classification"
    assert row["applicability"] == "rejected"


def test_rejected_context_patch_does_not_leak_into_later_accepted_patch() -> None:
    parameters = {"mrta.global_load_penalty": 0.015}
    directives = [
        _directive(
            target="mrta",
            parameter="global_load_penalty",
            value=0.01,
            plan_id="ortools-candidate",
        ),
        _directive(
            target="mrta",
            parameter="global_load_penalty",
            value=0.01,
            plan_id="balanced-candidate",
        ),
    ]
    candidates = [
        {
            "plan_id": "ortools-candidate",
            "strategy_name": "ortools_cp_sat",
            "metrics": {"game_load_balance_score": 0.5},
        },
        {
            "plan_id": "balanced-candidate",
            "strategy_name": "game_balanced",
            "metrics": {"game_load_balance_score": 0.5},
        },
    ]

    result = ContextualParameterValidator().apply(
        ParameterValidator().apply(directives, parameters),
        parameters,
        {"candidate_plans": candidates, "current_plan": candidates[0]},
    )

    assert result["parameters"]["mrta.global_load_penalty"] == 0.025
    assert len(result["accepted"]) == 1
    assert result["accepted"][0]["before"] == 0.015
    assert result["accepted"][0]["after"] == 0.025
    assert result["rejected"][0]["target_plan_id"] == "ortools-candidate"


def test_fallback_traffic_guidance_requires_observed_trigger() -> None:
    no_risk = [{"plan_id": "p", "evidence": {
        "traffic_conflict_count": 0,
        "path_failed_count": 0,
        "terminal_egress_failed_count": 0,
    }}]
    path_failure = [{"plan_id": "p", "evidence": {
        "traffic_conflict_count": 0,
        "path_failed_count": 1,
        "terminal_egress_failed_count": 0,
    }}]

    assert default_guidance(
        "TrafficSafetyAgent", "traffic_safety", no_risk
    ) == ([], [])
    directives, actions = default_guidance(
        "TrafficSafetyAgent", "traffic_safety", path_failure
    )
    assert actions == []
    assert [item["parameter"] for item in directives] == ["max_time"]


def test_energy_fallback_emits_only_complete_insert_charge_action() -> None:
    candidate = {
        "plan_id": "energy-risk",
        "strategy_name": "game_balanced",
        "assignments": [{"task_id": "task-1", "robot_id": "robot-1"}],
        "robot_schedules": [
            {
                "robot_id": "robot-1",
                "charging_actions": [
                    {"charging_position": {"x": 2, "y": 5}}
                ],
            }
        ],
        "metrics": {
            "canonical_score": 0.7,
            "game_energy_safety_score": 0.4,
            "energy_risk_score": 0.8,
            "energy_low_battery_robot_count": 1,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "energy_robot_details": [
                {
                    "task_id": "task-1",
                    "robot_id": "robot-1",
                    "risk_level": "critical",
                    "segment_type": "task_assignment",
                    "remaining_battery": 8.0,
                    "battery_before": 22.0,
                    "sequence_index": 0,
                    "applied_planned_charging_actions": 0,
                }
            ],
        },
    }

    evaluations = evaluate_candidate_plans([candidate], "energy_safety")
    directives, actions = default_guidance(
        "ChargingResourceAgent", "energy_safety", evaluations
    )

    assert directives == []
    assert len(actions) == 1
    action = actions[0]
    assert action["action_type"] == "INSERT_CHARGE"
    assert action["target_plan_id"] == "energy-risk"
    assert action["task_id"] == "task-1"
    assert action["robot_id"] == "robot-1"
    assert action["charging_position"] == {"x": 2, "y": 5}


def test_energy_fallback_fails_closed_without_registered_charger_reference() -> None:
    candidate = {
        "plan_id": "energy-risk",
        "strategy_name": "game_balanced",
        "assignments": [{"task_id": "task-1", "robot_id": "robot-1"}],
        "robot_schedules": [{"robot_id": "robot-1", "charging_actions": []}],
        "metrics": {
            "canonical_score": 0.7,
            "game_energy_safety_score": 0.4,
            "energy_risk_score": 0.8,
            "energy_low_battery_robot_count": 1,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "energy_robot_details": [
                {
                    "task_id": "task-1",
                    "robot_id": "robot-1",
                    "risk_level": "critical",
                    "remaining_battery": 8.0,
                }
            ],
        },
    }

    evaluations = evaluate_candidate_plans([candidate], "energy_safety")

    assert default_guidance(
        "ChargingResourceAgent", "energy_safety", evaluations
    ) == ([], [])


def test_energy_fallback_prioritizes_true_zero_battery_risk() -> None:
    candidate = {
        "plan_id": "energy-risk",
        "strategy_name": "game_balanced",
        "assignments": [
            {"task_id": "task-zero", "robot_id": "robot-1"},
            {"task_id": "task-one", "robot_id": "robot-2"},
        ],
        "robot_schedules": [
            {
                "robot_id": "robot-1",
                "charging_actions": [
                    {"charging_position": {"x": 2, "y": 5}}
                ],
            }
        ],
        "metrics": {
            "canonical_score": 0.5,
            "game_energy_safety_score": 0.0,
            "energy_risk_score": 1.0,
            "energy_low_battery_robot_count": 2,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "energy_robot_details": [
                {
                    "task_id": "task-one",
                    "robot_id": "robot-2",
                    "risk_level": "critical",
                    "remaining_battery": 1.0,
                    "sequence_index": 1,
                    "applied_planned_charging_actions": 0,
                },
                {
                    "task_id": "task-zero",
                    "robot_id": "robot-1",
                    "risk_level": "critical",
                    "remaining_battery": 0.0,
                    "sequence_index": 0,
                    "applied_planned_charging_actions": 0,
                },
            ],
        },
    }

    evaluations = evaluate_candidate_plans([candidate], "energy_safety")
    _, actions = default_guidance(
        "ChargingResourceAgent", "energy_safety", evaluations
    )

    assert actions[0]["task_id"] == "task-zero"
    assert actions[0]["evidence"]["remaining_battery"] == 0.0


def test_optimization_profile_records_contextual_rejection() -> None:
    candidate = {
        "plan_id": "ortools-candidate",
        "strategy_name": "ortools_cp_sat",
        "metrics": {"game_load_balance_score": 0.5},
    }
    profile = _optimization_profile(
        {
            "optimization_directives": [
                {
                    "agent": "RobotResourceAgent",
                    "target": "mrta",
                    "parameter": "global_load_penalty",
                    "operation": "increase",
                    "value": 0.01,
                    "reason": "Reduce observed load concentration.",
                    "evidence": {"selected_plan_id": "ortools-candidate"},
                }
            ]
        },
        {"observed_metrics": {}},
        1,
        20,
        "run-context",
        candidate_plans=[candidate],
        current_plan=candidate,
    )

    assert profile["global_load_penalty"] == 0.015
    row = profile["rejected_parameter_directives"][0]
    assert row["target_plan_id"] == "ortools-candidate"
    assert row["target_strategy"] == "ortools_cp_sat"
    assert row["rejected_reason"].startswith("not_consumed_by_target_strategy")
