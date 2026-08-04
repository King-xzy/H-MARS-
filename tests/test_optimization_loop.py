"""Tests for LLM-guided optimization loop."""

from pathlib import Path

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.orchestration.experiment_treatment import ExperimentTreatment
from hmars.orchestration.optimization_loop import (
    OptimizationLoop,
    _regeneration_integrity_failures,
    _select_best_candidate,
)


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


class _StableQualityGate:
    def evaluate(self, plan, candidates, game_summary):
        score = float(plan.get("metrics", {}).get("canonical_score", 0.0))
        return {
            "accepted": True,
            "should_optimize": False,
            "quality_level": "good",
            "base_score": score,
            "hard_violations": [],
            "soft_risks": [],
            "reasons": [],
            "observed_metrics": {},
        }


class _CapturingIncrementalChain:
    def __init__(self, improved_plan: dict):
        self.improved_plan = improved_plan
        self.calls: list[dict] = []

    def cache_snapshot(self) -> dict:
        return {}

    def restore_cache(self, snapshot: dict) -> None:
        return None

    def run_incremental_scheduling_chain(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return {
            "success": True,
            "scored_plans": [self.improved_plan],
            "game_scoring_summary": {},
        }


def test_g4_debate_compromise_triggers_one_algorithm_round(tmp_path: Path) -> None:
    baseline = {
        "plan_id": "baseline",
        "strategy_name": "test",
        "assignments": [],
        "total_score": 0.60,
        "metrics": {
            "canonical_score": 0.60,
            "game_total_score": 0.60,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    }
    improved = {
        **baseline,
        "plan_id": "improved",
        "total_score": 0.75,
        "metrics": {**baseline["metrics"], "canonical_score": 0.75, "game_total_score": 0.75},
    }
    opinion = {
        "opinion_id": "traffic-opinion",
        "agent_name": "TrafficSafetyAgent",
        "role": "traffic_safety",
        "plan_id": "baseline",
        "position": "suggest",
        "objective": "traffic_safety",
        "reason": "Reduce the accepted conflict threshold.",
        "confidence": 0.9,
        "evidence": [],
        "metadata": {
            "selected_plan_id": "baseline",
            "optimization_directives": [
                {
                    "agent": "TrafficSafetyAgent",
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "reason": "Reduce the accepted conflict threshold.",
                }
            ],
        },
    }
    debate = A2ADebateCoordinator().run(
        baseline,
        [baseline],
        [opinion],
        treatment_id="G4",
        enabled_agent_roles=("traffic_safety",),
    )
    compromise_opinion = {
        "agent_name": "A2ADebateCoordinator",
        "objective": "multi_agent_compromise",
        "position": "suggest",
        "plan_id": debate["recommended_candidate_id"],
        "metadata": {
            "optimization_directives": debate["compromise_directives"],
            "optimization_actions": debate["compromise_actions"],
        },
    }
    chain = _CapturingIncrementalChain(improved)
    treatment = ExperimentTreatment.preset(
        "M4",
        debate_treatment_id="G4",
    ).model_copy(update={"enabled_agent_roles": ("traffic_safety",)})

    result = OptimizationLoop(
        quality_gate=_StableQualityGate(),
        tool_chain_runner=chain,
        output_dir=str(tmp_path),
    ).run(
        run_id="g4-compromise-run",
        user_goal="test G4 compromise execution",
        best_plan=baseline,
        scored_plans=[baseline],
        agent_opinions=[compromise_opinion],
        experiment_treatment=treatment,
        workflow_phase="simulation_feedback",
        optimization_session_id="opt_session_test_feedback_1",
    )

    trace = result["optimization_trace"]
    assert trace["executable_agent_guidance_present"] is True
    assert trace["workflow_phase"] == "simulation_feedback"
    assert trace["optimization_session_id"] == "opt_session_test_feedback_1"
    assert trace["completed_optimization_rounds"] == 1
    assert len(chain.calls) == 1
    profile = chain.calls[0]["optimization_profile"]
    assert profile["accepted_parameter_directives"][0]["agent"] == "TrafficSafetyAgent"
    assert (
        profile["accepted_parameter_directives"][0]["canonical_parameter"]
        == "traffic.critical_conflict_threshold"
    )
    assert trace["changed_by_agent_guidance"] is True
    round_one = trace["rounds"][1]
    assert round_one["workflow_phase"] == "simulation_feedback"
    assert round_one["optimization_session_id"] == "opt_session_test_feedback_1"
    assert round_one["optimization_scope"] in {
        "MRTA", "MAPF", "TRAFFIC", "CHARGING", "RULE_RAG", "SCORING"
    }
    assert round_one["source_plan_id"] == "baseline"
    metrics = result["best_plan"]["metrics"]
    assert metrics["base_plan_id"] == "improved"
    assert metrics["candidate_lineage_id"] == "improved"
    assert metrics["parent_plan_id"] is None
    assert metrics["optimization_phase"] == (
        f"simulation_feedback:{round_one['optimization_scope']}"
    )
    assert len(metrics["optimization_content_hash"]) == 64
    assert len(metrics["semantic_plan_hash"]) == 64
    assert len(metrics["plan_version_hash"]) == 64
    assert result["best_plan"]["plan_id"].endswith(
        metrics["plan_version_hash"][:12]
    )


def test_optimization_selector_never_prefers_infeasible_candidate() -> None:
    feasible = {
        "plan_id": "feasible",
        "metrics": {
            "canonical_score": 0.65,
            "game_total_score": 0.65,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "traffic_conflict_count": 2,
            "energy_risk_score": 0.2,
        },
    }
    infeasible = {
        "plan_id": "infeasible",
        "metrics": {
            "canonical_score": 0.99,
            "game_total_score": 0.99,
            "hard_constraint_feasible": False,
            "hard_violation_count": 1,
            "traffic_conflict_count": 0,
            "energy_risk_score": 0.0,
        },
    }

    selected = _select_best_candidate([infeasible, feasible], infeasible)

    assert selected["plan_id"] == "feasible"


def test_regeneration_context_failure_is_recorded_fail_closed() -> None:
    failures = _regeneration_integrity_failures(
        {
            "scored_plans": [
                {
                    "metrics": {
                        "hard_violations": [
                            {"code": "validation_context_incomplete"},
                            {"code": "unknown_robot_assignment"},
                            {"code": "charging_resource_missing"},
                            {"code": "vertex_collision"},
                        ]
                    }
                }
            ]
        }
    )

    assert failures == [
        "charging_resource_missing",
        "unknown_robot_assignment",
        "validation_context_incomplete",
    ]
