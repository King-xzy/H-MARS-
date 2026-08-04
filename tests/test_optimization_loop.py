"""Tests for LLM-guided optimization loop."""

import json
from pathlib import Path

from hmars.a2a.debate import A2ADebateCoordinator
from hmars.orchestration.experiment_treatment import ExperimentTreatment
from hmars.orchestration.optimization_loop import (
    OptimizationLoop,
    _regeneration_integrity_failures,
    _select_best_candidate,
)
from hmars.orchestration.optimization_coordinator import (
    _bind_compromise_proposals,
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


def test_finalized_optimization_trace_replaces_the_draft_artifact(
    tmp_path: Path,
) -> None:
    loop = OptimizationLoop(output_dir=str(tmp_path))
    draft = {
        "run_id": "run-trace-finalization",
        "proposal_causality": [{"proposal_id": "execution-child"}],
    }
    path = loop.persist_optimization_trace(draft)
    finalized = {
        **draft,
        "proposal_causality": [
            {"proposal_id": "execution-child"},
            {
                "proposal_id": "round2-source",
                "execution_child_proposal_id": "execution-child",
            },
        ],
    }

    persisted_path = loop.persist_optimization_trace(finalized, path=path)

    assert persisted_path == path
    assert json.loads(Path(path).read_text(encoding="utf-8")) == finalized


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


class _AlwaysOptimizeGate(_StableQualityGate):
    def evaluate(self, plan, candidates, game_summary):
        result = super().evaluate(plan, candidates, game_summary)
        result.update(
            {
                "accepted": False,
                "should_optimize": True,
                "quality_level": "poor",
                "soft_risks": ["low_completion"],
                "observed_metrics": {
                    "completion_rate": 0.5,
                    "energy_risk_score": 0.9,
                },
            }
        )
        return result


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


def _zero_round_baseline() -> dict:
    return {
        "plan_id": "zero-round-baseline",
        "strategy_name": "test",
        "assignments": [],
        "total_score": 0.5,
        "metrics": {
            "canonical_score": 0.5,
            "game_total_score": 0.5,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    }


def test_treatment_zero_rounds_records_disabled_without_running_chain(
    tmp_path: Path,
) -> None:
    baseline = _zero_round_baseline()
    chain = _CapturingIncrementalChain(baseline)

    result = OptimizationLoop(
        quality_gate=_AlwaysOptimizeGate(),
        tool_chain_runner=chain,
        output_dir=str(tmp_path),
    ).run(
        run_id="zero-round-treatment",
        user_goal="record truthful stop reason",
        best_plan=baseline,
        scored_plans=[baseline],
        experiment_treatment=ExperimentTreatment.preset("M2"),
    )

    trace = result["optimization_trace"]
    assert chain.calls == []
    assert trace["stopped_reason"] == "optimization_disabled_by_treatment"
    assert trace["completed_optimization_rounds"] == 0
    assert result["best_plan"] == baseline


def test_untriggered_gate_keeps_quality_gate_not_triggered_reason(
    tmp_path: Path,
) -> None:
    baseline = _zero_round_baseline()

    result = OptimizationLoop(
        quality_gate=_StableQualityGate(),
        output_dir=str(tmp_path),
    ).run(
        run_id="zero-round-stable",
        user_goal="retain untriggered semantics",
        best_plan=baseline,
        scored_plans=[baseline],
        experiment_treatment=ExperimentTreatment.preset("M2"),
    )

    assert result["optimization_trace"]["stopped_reason"] == (
        "quality_gate_not_triggered"
    )
    assert result["best_plan"] == baseline


def test_formal_no_proposal_round_cannot_execute_hidden_quality_gate_patch(
    tmp_path: Path,
) -> None:
    baseline = {
        "plan_id": "baseline-no-action",
        "strategy_name": "game_balanced",
        "assignments": [],
        "total_score": 0.50,
        "metrics": {
            "canonical_score": 0.50,
            "game_total_score": 0.50,
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    }
    higher_scoring_existing_candidate = {
        **baseline,
        "plan_id": "preexisting-higher-score",
        "total_score": 0.90,
        "metrics": {
            **baseline["metrics"],
            "canonical_score": 0.90,
            "game_total_score": 0.90,
        },
    }
    chain = _CapturingIncrementalChain(baseline)

    result = OptimizationLoop(
        quality_gate=_AlwaysOptimizeGate(),
        tool_chain_runner=chain,
        output_dir=str(tmp_path),
    ).run(
        run_id="formal-no-action",
        user_goal="verify treatment isolation",
        best_plan=baseline,
        scored_plans=[baseline, higher_scoring_existing_candidate],
        agent_opinions=[],
        experiment_treatment=ExperimentTreatment.preset("M1"),
    )

    assert chain.calls == []
    round_one = result["optimization_trace"]["rounds"][1]
    assert round_one["validated_executable_proposal_count"] == 0
    assert round_one["regeneration_skipped_reason"] == (
        "no_validated_executable_proposals"
    )
    assert round_one["translated_parameters"] == []
    assert round_one["selection_locked_reason"] == (
        "formal_zero_proposal_preserve_current_plan"
    )
    assert round_one["proposed_plan_id"] == "baseline-no-action"
    assert round_one["new_best_plan_id"] == "baseline-no-action"
    assert round_one["adopted"] is False
    assert round_one["formal_parameter_baseline_policy"] == (
        "fixed_no_implicit_quality_gate_patch"
    )
    assert result["best_plan"]["plan_id"] == "baseline-no-action"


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
            "traffic_conflict_count": 3,
        },
    }
    improved = {
        **baseline,
        # Incremental regeneration preserves the candidate lineage; only the
        # OptimizationLoop may attach the new version identifier.
        "plan_id": "baseline",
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
    # Production OptimizationCoordinator binds every Round-2 proposal before
    # handing it to OptimizationLoop.  This lower-level loop test must perform
    # the same contract step instead of executing anonymous guidance.
    _bind_compromise_proposals(
        debate,
        default_origin="native_round2",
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
    assert metrics["base_plan_id"] == "baseline"
    assert metrics["candidate_lineage_id"] == "baseline"
    assert metrics["parent_plan_id"] == "baseline"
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
