"""Tests for executable, whitelist-controlled optimization directives."""

from hmars.orchestration.optimization_directive import OptimizationDirective, ParameterValidator
from hmars.orchestration.optimization_loop import _optimization_profile


def test_parameter_validator_applies_whitelist_and_rejects_unknown_parameter() -> None:
    """LLM directives may only mutate safe algorithm parameters."""

    directives = [
        OptimizationDirective(
            agent="TrafficSafetyAgent",
            target="game_scoring",
            parameter="traffic_safety_weight",
            operation="increase",
            value=0.15,
            reason="Traffic risk is high.",
            evidence={"conflicts": 3},
            confidence=0.9,
            expected_effect="Prefer safer candidates.",
        ),
        OptimizationDirective(
            agent="TrafficSafetyAgent",
            target="mapf",
            parameter="shell_command",
            operation="set",
            value=1,
            reason="invalid",
        ),
    ]
    result = ParameterValidator().apply(
        directives,
        {"game_scoring.traffic_safety_weight": 0.15},
    )

    assert result["parameters"]["game_scoring.traffic_safety_weight"] == 0.30
    assert len(result["accepted"]) == 1
    assert result["rejected"][0]["rejected_reason"] == "parameter_not_whitelisted"


def test_parameter_validator_rejects_no_effect_patch() -> None:
    """An in-range directive is not accepted when it changes no algorithm input."""

    directive = OptimizationDirective(
        agent="JudgeAgent",
        target="mrta",
        parameter="global_load_penalty",
        operation="set",
        value=0.015,
        reason="Keep the current value.",
    )

    result = ParameterValidator().apply(
        [directive],
        {"mrta.global_load_penalty": 0.015},
    )

    assert result["accepted"] == []
    assert result["parameters"]["mrta.global_load_penalty"] == 0.015
    assert result["rejected"][0]["rejected_reason"] == "no_effect"


def test_optimization_profile_routes_directives_to_algorithm_layers() -> None:
    """Legacy advisor actions should become typed patches consumed by tools."""

    advice = {
        "directives": [
            {"action": "increase_traffic_safety_weight", "reason": "risk", "expected_effect": "safer"},
            {"action": "penalize_low_battery_long_distance_assignment", "reason": "energy"},
        ],
        "score_adjustments": [{"objective": "traffic_safety", "delta": 0.10, "reason": "risk"}],
    }
    profile = _optimization_profile(
        advice,
        {
            "observed_metrics": {
                "path_failed_count": 1,
                "traffic_conflict_count": 2,
                "energy_low_battery_robot_count": 1,
            }
        },
        1,
        20,
        "run-1",
    )

    assert profile["accepted_parameter_directives"]
    assert profile["mapf_max_time"] == 250
    assert profile["low_battery_threshold"] == 35.0
    assert profile["charging_parameters"]["reserve_battery"] == 12.0
    assert profile["scoring_weights"]["traffic_safety_weight"] > 0.15


def test_global_workload_directive_reaches_mrta_profile() -> None:
    advice = {
        "directives": [
            {
                "action": "rebalance_global_robot_workload",
                "reason": "deadline risk",
                "expected_effect": "shorter makespan",
            }
        ]
    }

    profile = _optimization_profile(
        advice,
        {"observed_metrics": {"load_balance_score": 0.70}},
        1,
        20,
        "run-load",
    )

    assert profile["global_load_penalty"] == 0.035
    assert any(
        row.get("canonical_parameter") == "mrta.global_load_penalty"
        for row in profile["accepted_parameter_directives"]
    )


def test_noop_typed_directive_does_not_mask_effective_legacy_patch() -> None:
    advice = {
        "optimization_directives": [
            {
                "agent": "JudgeAgent",
                "target": "mrta",
                "parameter": "global_load_penalty",
                "operation": "set",
                "value": 0.015,
                "reason": "The current value is already 0.015.",
            }
        ],
        "directives": [
            {
                "action": "rebalance_global_robot_workload",
                "source_agent": "RobotResourceAgent",
                "reason": "Apply an actual bounded workload change.",
            }
        ],
    }

    profile = _optimization_profile(
        advice,
        {"observed_metrics": {"load_balance_score": 0.70}},
        1,
        20,
        "run-noop-mask",
    )

    assert profile["global_load_penalty"] == 0.035
    assert any(
        item.get("rejected_reason") == "no_effect"
        and item.get("agent") == "JudgeAgent"
        for item in profile["rejected_parameter_directives"]
    )
    assert any(
        item.get("canonical_parameter") == "mrta.global_load_penalty"
        and item.get("agent") == "RobotResourceAgent"
        for item in profile["accepted_parameter_directives"]
    )
