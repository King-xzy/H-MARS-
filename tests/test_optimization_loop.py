"""Tests for LLM-guided optimization loop."""

from pathlib import Path

from hmars.orchestration.optimization_loop import OptimizationLoop


def test_optimization_loop_saves_artifacts_and_keeps_algorithm_boundary(tmp_path: Path) -> None:
    risky = {
        "plan_id": "plan_risky",
        "strategy_name": "risky",
        "assignments": [{"task_id": "t1"}],
        "total_score": 0.58,
        "metrics": {
            "game_total_score": 0.58,
            "traffic_conflict_count": 8,
            "traffic_severity_score": 8,
            "energy_risk_score": 0.9,
            "energy_low_battery_robot_count": 1,
        },
    }
    safer = {
        "plan_id": "plan_traffic_safe",
        "strategy_name": "traffic_safe",
        "assignments": [{"task_id": "t1"}],
        "total_score": 0.57,
        "metrics": {
            "game_total_score": 0.57,
            "traffic_conflict_count": 0,
            "traffic_severity_score": 0,
            "energy_risk_score": 0.0,
            "energy_low_battery_robot_count": 0,
        },
    }

    result = OptimizationLoop(output_dir=str(tmp_path)).run(
        run_id="run-test",
        user_goal="test",
        best_plan=risky,
        scored_plans=[risky, safer],
        game_summary={"best_score": 0.58},
    )

    assert result["optimization_trace"]["algorithm_boundary"]
    assert result["plan_quality_gate"]["quality_level"] in {"poor", "acceptable", "good", "excellent"}
    assert result["artifact_paths"]["optimization_trace_path"]
    assert Path(result["artifact_paths"]["optimization_trace_path"]).exists()
    assert result["llm_optimization_advice"]["advisor_source"] == "algorithmic_advisor"
