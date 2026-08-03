"""Outer optimization loop for LLM-guided, algorithm-validated plan selection."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.core.config import load_yaml_file
from hmars.core.output_paths import resolve_output_path
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.orchestration.experiment_treatment import (
    ExperimentTreatment,
    normalize_experiment_treatment,
)
from hmars.orchestration.llm_optimization_advisor import LLMOptimizationAdvisor
from hmars.orchestration.optimization_action import parse_optimization_actions
from hmars.orchestration.optimization_directive import OptimizationDirective, ParameterValidator
from hmars.orchestration.optimization_scope import OptimizationScope
from hmars.orchestration.plan_quality_gate import PlanQualityGate, PlanQualityGateConfig
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class OptimizationLoopConfig:
    """Stopping and search limits for the outer algorithmic optimization loop."""

    max_optimization_rounds: int = 5
    min_score_improvement: float = 0.01
    max_stagnant_rounds: int = 2
    target_quality_levels: tuple[str, ...] = ("good", "excellent")
    max_deep_evaluation_top_k: int = 20

    @classmethod
    def from_algorithm_config(cls, path: str | Path = "configs/algorithm_config.yaml") -> "OptimizationLoopConfig":
        data = load_yaml_file(path) if Path(path).exists() else {}
        values = data.get("optimization_loop", {}) if isinstance(data, dict) else {}
        if not isinstance(values, dict):
            return cls()
        allowed = cls.__dataclass_fields__
        normalized = {key: value for key, value in values.items() if key in allowed}
        if isinstance(normalized.get("target_quality_levels"), list):
            normalized["target_quality_levels"] = tuple(str(item) for item in normalized["target_quality_levels"])
        return cls(**normalized)


class OptimizationLoop:
    """Regenerate, validate, and compare candidates until a safe stopping condition is met."""

    def __init__(
        self,
        llm_service: AgentLLMService | None = None,
        quality_gate: PlanQualityGate | None = None,
        tool_chain_runner: ToolChainRunner | None = None,
        output_dir: str = "outputs/schedules",
        max_optimization_rounds: int | None = None,
        config: OptimizationLoopConfig | None = None,
    ):
        self.llm_service = llm_service
        self.config = config or OptimizationLoopConfig.from_algorithm_config()
        if max_optimization_rounds is not None:
            self.config = OptimizationLoopConfig(
                **{**asdict(self.config), "max_optimization_rounds": max_optimization_rounds}
            )
        self.quality_gate = quality_gate or PlanQualityGate(PlanQualityGateConfig.from_algorithm_config())
        self.tool_chain_runner = tool_chain_runner
        self.output_dir = output_dir

    def run(
        self,
        run_id: str,
        user_goal: str,
        best_plan: dict[str, Any] | None,
        scored_plans: list[dict[str, Any]] | None,
        game_summary: dict[str, Any] | None = None,
        agent_opinions: list[dict[str, Any]] | None = None,
        data_dir: str = "data/sample",
        experiment_treatment: ExperimentTreatment | dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Run bounded multi-round optimization while preserving the algorithm validation boundary."""

        treatment = normalize_experiment_treatment(experiment_treatment)
        effective_opinions = _filter_opinions_for_treatment(
            agent_opinions or [],
            treatment,
        )
        max_rounds = (
            treatment.max_optimization_rounds
            if treatment is not None
            else self.config.max_optimization_rounds
        )
        candidates = [deepcopy(plan) for plan in (scored_plans or []) if isinstance(plan, dict)]
        if best_plan and not any(plan.get("plan_id") == best_plan.get("plan_id") for plan in candidates):
            candidates.insert(0, deepcopy(best_plan))
        current_best = deepcopy(best_plan or (candidates[0] if candidates else {}))

        initial_gate = self.quality_gate.evaluate(current_best, candidates, game_summary)
        current_gate = initial_gate
        final_best = current_best
        final_candidates = candidates
        latest_advice = _empty_advice(current_best)
        advice_history: list[dict[str, Any]] = []
        score_adjustments: list[dict[str, Any]] = []
        stagnant_rounds = 0
        stopped_reason = "quality_gate_not_triggered"
        initial_score = _base_score(current_best)
        rounds = [
            {
                "round": 0,
                "stage": "initial",
                "best_plan_id": current_best.get("plan_id"),
                "best_score": initial_gate.get("base_score"),
                "quality_level": initial_gate.get("quality_level"),
                "quality_reasons": initial_gate.get("reasons", []),
            }
        ]

        has_executable_agent_guidance = any(
            isinstance(opinion, dict)
            and isinstance(opinion.get("metadata"), dict)
            and bool(
                opinion["metadata"].get("optimization_directives")
                or opinion["metadata"].get("optimization_actions")
            )
            for opinion in effective_opinions
        )
        if (
            (initial_gate.get("should_optimize") or has_executable_agent_guidance)
            and candidates
            and max_rounds > 0
        ):
            stopped_reason = "max_optimization_rounds_reached"
            for round_number in range(1, max_rounds + 1):
                previous_candidates = final_candidates
                if treatment is None or treatment.optimization_advisor_enabled:
                    latest_advice = LLMOptimizationAdvisor(self.llm_service).advise(
                        user_goal,
                        final_best,
                        current_gate,
                        final_candidates,
                        effective_opinions,
                    )
                else:
                    latest_advice = _empty_advice(final_best)
                    latest_advice["advisor_source"] = "disabled_by_experiment_treatment"
                latest_advice = _merge_agent_guidance(latest_advice, effective_opinions)
                advice_history.append({"round": round_number, **deepcopy(latest_advice)})
                profile = _optimization_profile(
                    latest_advice,
                    current_gate,
                    round_number,
                    self.config.max_deep_evaluation_top_k,
                    run_id,
                    treatment,
                )
                generated_result: dict[str, Any] = {}
                regenerated = False
                regeneration_integrity_failures: list[str] = []
                optimization_scope = OptimizationScope.from_profile(profile)
                cache_snapshot = self.tool_chain_runner.cache_snapshot() if self.tool_chain_runner is not None else {}
                if (
                    self.tool_chain_runner is not None
                    and (treatment is None or treatment.regeneration_enabled)
                ):
                    generated_result = self.tool_chain_runner.run_incremental_scheduling_chain(
                        optimization_profile=profile,
                        scope=optimization_scope,
                        data_dir=data_dir,
                    )
                    regeneration_integrity_failures = (
                        _regeneration_integrity_failures(generated_result)
                    )
                    if generated_result.get("success"):
                        regenerated_plans = generated_result.get("scored_plans", [])
                        if isinstance(regenerated_plans, list) and regenerated_plans:
                            final_candidates = _version_regenerated_plans(
                                regenerated_plans, run_id, round_number
                            )
                            regenerated = True

                if treatment is not None and treatment.freeze_evaluation_weights:
                    ranked_candidates = deepcopy(final_candidates)
                    round_adjustments = []
                else:
                    ranked_candidates, round_adjustments = _apply_advice_to_candidates(
                        final_candidates,
                        latest_advice,
                    )
                score_adjustments.extend({"round": round_number, **item} for item in round_adjustments)
                proposed_best = _select_best_candidate(ranked_candidates, final_best)
                proposed_gate = self.quality_gate.evaluate(
                    proposed_best,
                    ranked_candidates,
                    generated_result.get("game_scoring_summary", game_summary or {}),
                )
                adopted = _is_quality_improvement(current_gate, proposed_gate, final_best, proposed_best, self.config)
                previous_score = _base_score(final_best)
                if adopted:
                    final_best = proposed_best
                    final_candidates = ranked_candidates
                    current_gate = proposed_gate
                    stagnant_rounds = 0
                else:
                    final_candidates = previous_candidates
                    if self.tool_chain_runner is not None:
                        self.tool_chain_runner.restore_cache(cache_snapshot)
                    stagnant_rounds += 1
                round_score = _base_score(final_best)
                rounds.append(
                    {
                        "round": round_number,
                        "stage": "multi_agent_llm_guided_regeneration" if regenerated else "bounded_rerank_fallback",
                        "advisor_source": latest_advice.get("advisor_source"),
                        "directives": latest_advice.get("directives", []),
                        "translated_parameters": profile.get("translated_parameters", []),
                        "accepted_parameter_directives": profile.get("accepted_parameter_directives", []),
                        "rejected_parameter_directives": profile.get("rejected_parameter_directives", []),
                        "accepted_structural_actions": profile.get("structural_actions", []),
                        "rejected_structural_actions": profile.get("rejected_structural_actions", []),
                        "structural_action_report": generated_result.get("structural_action_report", {}),
                        "optimization_scope": optimization_scope.value,
                        "recomputed_stages": list(optimization_scope.stages),
                        "candidate_count": len(ranked_candidates),
                        "regenerated_candidate_count": len(ranked_candidates) if regenerated else 0,
                        "regeneration_integrity_failures": regeneration_integrity_failures,
                        "reranked_candidate_count": len(ranked_candidates),
                        "proposed_plan_id": proposed_best.get("plan_id"),
                        "new_best_plan_id": final_best.get("plan_id"),
                        "new_best_score": round_score,
                        "selection_score": _plan_score(final_best),
                        "quality_level": current_gate.get("quality_level"),
                        "round_improvement": round(round_score - previous_score, 4),
                        "adopted": adopted,
                        "stagnant_rounds": stagnant_rounds,
                        "algorithm_validation": list(optimization_scope.stages),
                        "cached_validation_stages": [
                            stage
                            for stage in ("WES", "MRTA", "MAPF", "TRAFFIC", "CHARGING", "RULE_RAG")
                            if stage not in optimization_scope.stages
                        ],
                    }
                )
                if current_gate.get("accepted") and current_gate.get("quality_level") in self.config.target_quality_levels:
                    stopped_reason = "target_quality_reached"
                    break
                if not current_gate.get("hard_violations") and not current_gate.get("soft_risks"):
                    stopped_reason = "zero_hard_and_soft_risks"
                    break
                if stagnant_rounds >= self.config.max_stagnant_rounds:
                    stopped_reason = "score_or_risk_no_longer_improving"
                    break

        final_gate = current_gate
        final_score = _base_score(final_best)
        improvement = round(final_score - initial_score, 4)
        real_advice_applied = any(
            item.get("advisor_source") == "real_api" and round_item.get("adopted")
            for item, round_item in zip(advice_history, rounds[1:])
        )
        algorithmic_advice_applied = any(
            item.get("advisor_source") != "real_api" and round_item.get("adopted")
            for item, round_item in zip(advice_history, rounds[1:])
        )
        agent_guidance_applied = any(
            round_item.get("adopted")
            and bool(
                round_item.get("accepted_parameter_directives")
                or round_item.get("accepted_structural_actions")
            )
            for round_item in rounds[1:]
        )
        latest_advice["advice_history"] = advice_history
        latest_advice["agent_guidance"] = _agent_guidance_summary(effective_opinions)

        trace = {
            "run_id": run_id,
            "created_at": utc_now_str(),
            "max_optimization_rounds": max_rounds,
            "experiment_treatment": (
                treatment.model_dump(mode="json") if treatment is not None else None
            ),
            "rounds": rounds,
            "initial_plan_id": current_best.get("plan_id"),
            "initial_quality_level": initial_gate.get("quality_level"),
            "final_plan_id": final_best.get("plan_id"),
            "final_quality_level": final_gate.get("quality_level"),
            "changed_by_llm_guidance": real_advice_applied,
            "changed_by_algorithmic_guidance": algorithmic_advice_applied,
            "changed_by_agent_guidance": agent_guidance_applied,
            "executable_agent_guidance_present": has_executable_agent_guidance,
            "score_improvement": improvement,
            "stopped_reason": stopped_reason,
            "completed_optimization_rounds": max(0, len(rounds) - 1),
            "regeneration_integrity_failures": sorted(
                {
                    str(failure)
                    for round_item in rounds[1:]
                    for failure in round_item.get(
                        "regeneration_integrity_failures", []
                    )
                }
            ),
            "algorithm_boundary": (
                "LLM and Agent proposals are parsed into whitelist parameters or "
                "validated structural actions; deterministic algorithms regenerate "
                "and revalidate every adopted plan."
            ),
        }

        artifact_paths = {
            "plan_quality_gate_path": self._save("plan_quality_gate", {"run_id": run_id, **final_gate}),
            "optimization_trace_path": self._save("optimization_trace", trace),
            "llm_optimization_advice_path": self._save("llm_optimization_advice", {"run_id": run_id, **latest_advice}),
            "llm_score_adjustments_path": self._save(
                "llm_score_adjustments",
                {
                    "run_id": run_id,
                    "created_at": utc_now_str(),
                    "adjustment_count": len(score_adjustments),
                    "adjustments": score_adjustments,
                },
            ),
        }

        return {
            "best_plan": final_best,
            "candidate_plans": final_candidates,
            "plan_quality_gate": final_gate,
            "initial_plan_quality_gate": initial_gate,
            "llm_optimization_advice": latest_advice,
            "llm_score_adjustments": score_adjustments,
            "optimization_trace": trace,
            "artifact_paths": artifact_paths,
        }

    def _save(self, kind: str, payload: dict[str, Any]) -> str:
        target_dir = resolve_output_path(self.output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        path = target_dir / f"{kind}_{timestamp}.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump(to_jsonable(payload), file, ensure_ascii=False, indent=2)
        return str(path)


def _merge_agent_guidance(advice: dict[str, Any], opinions: list[dict[str, Any]]) -> dict[str, Any]:
    merged = deepcopy(advice)
    directives = [item for item in merged.get("directives", []) if isinstance(item, dict)]
    adjustments = [item for item in merged.get("score_adjustments", []) if isinstance(item, dict)]
    seen_actions = {str(item.get("action")) for item in directives}
    seen_objectives = {str(item.get("objective")) for item in adjustments}
    parameter_directives = [item for item in merged.get("optimization_directives", []) if isinstance(item, dict)]
    structural_actions = [item for item in merged.get("optimization_actions", []) if isinstance(item, dict)]
    directive_keys = {(str(item.get("agent")), str(item.get("target")), str(item.get("parameter"))) for item in parameter_directives}
    structural_keys = {
        (
            str(item.get("agent")),
            str(item.get("action_type")),
            str(item.get("target_plan_id")),
            str(item.get("task_id")),
            str(item.get("robot_id") or item.get("to_robot_id")),
        )
        for item in structural_actions
    }
    agents_with_parameter_directives = {str(item.get("agent")) for item in parameter_directives}
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        metadata = opinion.get("metadata", {}) if isinstance(opinion.get("metadata"), dict) else {}
        for directive in metadata.get("optimization_directives", []):
            if not isinstance(directive, dict):
                continue
            key = (str(directive.get("agent")), str(directive.get("target")), str(directive.get("parameter")))
            if key not in directive_keys:
                parameter_directives.append(deepcopy(directive)); directive_keys.add(key)
                agents_with_parameter_directives.add(str(directive.get("agent")))
        for action in metadata.get("optimization_actions", []):
            if not isinstance(action, dict):
                continue
            key = (
                str(action.get("agent")),
                str(action.get("action_type")),
                str(action.get("target_plan_id")),
                str(action.get("task_id")),
                str(action.get("robot_id") or action.get("to_robot_id")),
            )
            if key not in structural_keys:
                structural_actions.append(deepcopy(action))
                structural_keys.add(key)
    for item in _agent_guidance_summary(opinions):
        if str(item.get("agent_name")) in agents_with_parameter_directives:
            continue
        action = item.get("action")
        objective = item.get("objective")
        if action and action not in seen_actions:
            directives.append(
                {
                    "action": action,
                    "strength": abs(float(item.get("score_adjustment", 0.05) or 0.05)),
                    "reason": item.get("optimization_suggestion"),
                    "expected_effect": item.get("expected_effect"),
                    "source_agent": item.get("agent_name"),
                }
            )
            seen_actions.add(action)
        if objective and objective not in seen_objectives:
            adjustments.append(
                {
                    "objective": objective,
                    "delta": min(abs(float(item.get("score_adjustment", 0.05) or 0.05)), 0.10),
                    "reason": item.get("optimization_suggestion"),
                    "source_agent": item.get("agent_name"),
                }
            )
            seen_objectives.add(objective)
    merged["directives"] = directives
    merged["score_adjustments"] = adjustments
    merged["optimization_directives"] = parameter_directives
    merged["optimization_actions"] = structural_actions
    return merged


def _version_regenerated_plans(
    plans: list[dict[str, Any]], run_id: str, round_number: int,
) -> list[dict[str, Any]]:
    """Give algorithm-regenerated candidates immutable, traceable plan versions."""

    versioned = []
    run_token = str(run_id).replace("-", "")[:8] or "run"
    for plan in plans:
        if not isinstance(plan, dict):
            continue
        item = deepcopy(plan)
        base_plan_id = str(item.get("plan_id") or "candidate")
        item["plan_id"] = f"{base_plan_id}__opt_r{round_number}_{run_token}"
        metrics = item.setdefault("metrics", {})
        metrics["base_plan_id"] = base_plan_id
        metrics["optimization_round"] = round_number
        metrics["generated_by_agent_directives"] = True
        versioned.append(item)
    return versioned


def _agent_guidance_summary(opinions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    action_by_objective = {
        "order_priority": ("order_fulfillment", "increase_order_fulfillment_capacity", "提高订单覆盖率和紧急订单履约"),
        "robot_resource": ("load_balance", "rerun_assignment_with_load_balance", "改善机器人负载与资源利用"),
        "traffic_safety": ("traffic_safety", "increase_traffic_safety_weight", "降低路径冲突和拥堵风险"),
        "charging_resource": ("energy_safety", "penalize_low_battery_long_distance_assignment", "降低低电量长距离任务风险"),
        "rule_compliance": ("rule_compliance", "increase_rule_compliance_weight", "消除规则违规和硬约束冲突"),
    }
    rows = []
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        objective_key = str(opinion.get("objective", ""))
        if objective_key not in action_by_objective:
            continue
        objective, action, expected = action_by_objective[objective_key]
        metadata = opinion.get("metadata", {}) if isinstance(opinion.get("metadata"), dict) else {}
        default_adjustment = -0.06 if opinion.get("position") in {"oppose", "warning"} else -0.03
        rows.append(
            {
                "agent_name": opinion.get("agent_name"),
                "objective": objective,
                "position": opinion.get("position"),
                "score_adjustment": metadata.get("score_adjustment", default_adjustment),
                "optimization_suggestion": metadata.get("optimization_suggestion") or opinion.get("recommendation") or expected,
                "action": action,
                "expected_effect": expected,
                "conflicts_with": metadata.get("conflicts_with", []),
            }
        )
    return rows


def _optimization_profile(
    advice: dict[str, Any],
    gate: dict[str, Any],
    round_number: int,
    max_top_k: int,
    run_id: str,
    treatment: ExperimentTreatment | None = None,
) -> dict[str, Any]:
    weights = asdict(GameScoringConfig())
    freeze_evaluation_weights = bool(
        treatment is not None and treatment.freeze_evaluation_weights
    )
    parameter_validator_enabled = bool(
        treatment is None or treatment.parameter_validator_enabled
    )
    directive_execution_enabled = bool(
        parameter_validator_enabled
        and (treatment is None or treatment.directive_execution_enabled)
    )
    objective_to_weight = {
        "order_fulfillment": "order_fulfillment_weight",
        "deadline_satisfaction": "deadline_satisfaction_weight",
        "traffic_safety": "traffic_safety_weight",
        "energy_safety": "energy_safety_weight",
        "rule_compliance": "rule_compliance_weight",
        "load_balance": "load_balance_weight",
    }
    translated = []
    for adjustment in (
        [] if freeze_evaluation_weights else advice.get("score_adjustments", [])
    ):
        if not isinstance(adjustment, dict):
            continue
        objective = str(adjustment.get("objective", ""))
        weight_key = objective_to_weight.get(objective)
        if not weight_key:
            continue
        delta = _clip(_num(adjustment.get("delta")), 0.0, 0.20)
        translated.append({"parameter": f"game_scoring.{weight_key}", "delta": delta, "source": objective})
    positive_keys = [key for key in weights if not key.endswith("penalty_weight")]
    if not freeze_evaluation_weights:
        positive_total = sum(weights[key] for key in positive_keys) or 1.0
        for key in positive_keys:
            weights[key] = round(weights[key] / positive_total, 6)

    observed = gate.get("observed_metrics", {}) if isinstance(gate.get("observed_metrics"), dict) else {}
    completion = _num(observed.get("completion_rate"))
    max_tasks = min(3, 1 + round_number) if completion < 0.9 else 1
    low_battery_threshold = 35.0 if _num(observed.get("energy_risk_score")) > 0.7 else 30.0
    translated.extend(
        [
            {"parameter": "mrta.max_tasks_per_robot", "value": max_tasks, "reason": "提高当前 wave 的任务覆盖率"},
            {"parameter": "mrta.low_battery_threshold", "value": low_battery_threshold, "reason": "限制低电量长距离分配"},
            {"parameter": "deep_evaluation_top_k", "value": min(max_top_k, 5 + round_number * 5), "reason": "扩大完整算法校验候选范围"},
        ]
    )
    parameter_values: dict[str, float] = {
        "mrta.max_tasks_per_robot": float(max_tasks),
        "mrta.low_battery_threshold": low_battery_threshold,
        "mrta.global_load_penalty": 0.015,
        "mrta.local_load_penalty": 0.01,
        "mapf.max_time": 200.0,
        "traffic.critical_conflict_threshold": 3.0,
        "traffic.manual_review_severity_threshold": 5.0,
        "charging.low_battery_threshold": 30.0,
        "charging.safe_battery_threshold": 45.0,
        "charging.reserve_battery": 10.0,
        **{f"game_scoring.{key}": float(value) for key, value in weights.items() if not key.endswith("penalty_weight")},
    }
    typed_directives: list[OptimizationDirective] = []
    frozen_weight_rejections: list[dict[str, Any]] = []
    validator_disabled_rejections = (
        [
            {
                **item,
                "rejected_reason": "validator_disabled_fail_closed",
            }
            for item in advice.get("optimization_directives", [])
            if isinstance(item, dict)
        ]
        if not parameter_validator_enabled
        else []
    )
    for item in (
        advice.get("optimization_directives", [])
        if directive_execution_enabled
        else []
    ):
        if not isinstance(item, dict):
            continue
        if freeze_evaluation_weights and str(item.get("target")) == "game_scoring":
            frozen_weight_rejections.append(
                {**item, "rejected_reason": "evaluation_weight_frozen"}
            )
            continue
        try:
            typed_directives.append(OptimizationDirective(**item))
        except (TypeError, ValueError):
            continue
    for adjustment in (
        []
        if freeze_evaluation_weights or not directive_execution_enabled
        else advice.get("score_adjustments", [])
    ):
        if not isinstance(adjustment, dict):
            continue
        weight_key = objective_to_weight.get(str(adjustment.get("objective", "")))
        if not weight_key:
            continue
        typed_directives.append(
            OptimizationDirective(
                agent=str(adjustment.get("source_agent") or "LLMOptimizationAdvisor"),
                target="game_scoring",
                parameter=weight_key,
                operation="increase",
                value=_clip(_num(adjustment.get("delta")), 0.0, 0.20),
                reason=str(adjustment.get("reason") or "Increase weak-objective utility weight."),
                evidence={"objective": adjustment.get("objective")},
                confidence=0.7,
                expected_effect=f"Improve {adjustment.get('objective')} during candidate comparison.",
            )
        )
    action_map = {
        "increase_traffic_safety_weight": [
            ("mapf", "max_time", "increase", 50.0),
            ("traffic", "critical_conflict_threshold", "decrease", 1.0),
        ],
        "penalize_low_battery_long_distance_assignment": [
            ("mrta", "low_battery_threshold", "increase", 5.0),
            ("charging", "low_battery_threshold", "increase", 5.0),
            ("charging", "reserve_battery", "increase", 2.0),
        ],
        "increase_order_fulfillment_capacity": [
            ("mrta", "max_tasks_per_robot", "set", float(max_tasks)),
        ],
        "rebalance_global_robot_workload": [
            ("mrta", "global_load_penalty", "increase", 0.02),
        ],
    }
    # Only an executable typed change may suppress the deterministic legacy
    # translation for the same parameter.  Previously, an in-range no-op such
    # as ``set 0.015`` masked a later ``increase 0.02`` and made the recorded
    # Agent/Judge guidance appear accepted without changing any algorithm
    # input.
    typed_preview = ParameterValidator().apply(
        typed_directives,
        parameter_values,
    )
    protected_parameters = {
        str(item.get("canonical_parameter"))
        for item in typed_preview["accepted"]
        if item.get("canonical_parameter")
    }
    for legacy in (
        advice.get("directives", []) if directive_execution_enabled else []
    ):
        if not isinstance(legacy, dict):
            continue
        for target, parameter, operation, value in action_map.get(str(legacy.get("action", "")), []):
            if f"{target}.{parameter}" in protected_parameters:
                continue
            typed_directives.append(
                OptimizationDirective(
                    agent=str(legacy.get("source_agent") or "LLMOptimizationAdvisor"),
                    target=target,
                    parameter=parameter,
                    operation=operation,
                    value=value,
                    reason=str(legacy.get("reason") or legacy.get("action")),
                    evidence={"legacy_action": legacy.get("action")},
                    confidence=0.7,
                    expected_effect=str(legacy.get("expected_effect") or "Improve regenerated plan quality."),
                )
            )
    patch_result = ParameterValidator().apply(typed_directives, parameter_values)
    patch_result["rejected"].extend(frozen_weight_rejections)
    patch_result["rejected"].extend(validator_disabled_rejections)
    patched = patch_result["parameters"]
    patched_weights = {
        key: float(patched.get(f"game_scoring.{key}", value))
        for key, value in weights.items()
        if not key.endswith("penalty_weight")
    }
    if not freeze_evaluation_weights:
        patched_weight_total = sum(patched_weights.values()) or 1.0
        for key in patched_weights:
            weights[key] = round(patched_weights[key] / patched_weight_total, 6)
    raw_structural_actions = [
        item
        for item in advice.get("optimization_actions", [])
        if isinstance(item, dict)
    ]
    structural_enabled = bool(
        directive_execution_enabled
        and treatment is not None
        and treatment.structural_actions_enabled
    )
    parsed_actions, rejected_actions = parse_optimization_actions(
        raw_structural_actions if structural_enabled else []
    )
    if raw_structural_actions and not structural_enabled:
        rejected_actions.extend(
            {
                **item,
                "rejected_reason": (
                    "validator_disabled_fail_closed"
                    if not parameter_validator_enabled
                    else "structural_actions_disabled_by_treatment"
                ),
            }
            for item in raw_structural_actions
        )
    return {
        "run_id": run_id,
        "optimization_round": round_number,
        "strategies": (
            list(treatment.enabled_candidate_strategies)
            if treatment is not None
            else ["nearest_greedy", "auction_based", "game_balanced", "ortools_cp_sat"]
        ),
        "max_tasks_per_robot": int(patched["mrta.max_tasks_per_robot"]),
        "low_battery_threshold": float(patched["mrta.low_battery_threshold"]),
        "global_load_penalty": float(patched["mrta.global_load_penalty"]),
        "local_load_penalty": float(patched["mrta.local_load_penalty"]),
        "deep_evaluation_top_k": min(max_top_k, 5 + round_number * 5),
        "planner_name": "prioritized_mapf",
        "mapf_max_time": int(patched["mapf.max_time"]),
        "traffic_parameters": {
            "critical_conflict_threshold": int(patched["traffic.critical_conflict_threshold"]),
            "manual_review_severity_threshold": float(patched["traffic.manual_review_severity_threshold"]),
        },
        "charging_parameters": {
            "low_battery_threshold": float(patched["charging.low_battery_threshold"]),
            "safe_battery_threshold": float(patched["charging.safe_battery_threshold"]),
            "reserve_battery": float(patched["charging.reserve_battery"]),
        },
        "scoring_weights": weights,
        "evaluation_weights_frozen": freeze_evaluation_weights,
        "evaluate_all_candidates": bool(
            treatment is not None and treatment.evaluate_all_candidates
        ),
        "strict_solver": bool(treatment is not None and treatment.strict_solver),
        "enable_ortools": bool(treatment is not None),
        "structural_actions": [
            item.model_dump(mode="json")
            for item in parsed_actions
        ],
        "rejected_structural_actions": rejected_actions,
        "experiment_treatment": (
            treatment.model_dump(mode="json") if treatment is not None else None
        ),
        "translated_parameters": [*translated, *patch_result["accepted"]],
        "accepted_parameter_directives": patch_result["accepted"],
        "rejected_parameter_directives": patch_result["rejected"],
        "save_artifacts": True,
    }


def _select_best_candidate(candidates: list[dict[str, Any]], fallback: dict[str, Any]) -> dict[str, Any]:
    if not candidates:
        return deepcopy(fallback)

    def key(plan: dict[str, Any]) -> tuple[float, ...]:
        metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
        try:
            hard_violation_count = float(metrics["hard_violation_count"])
        except (KeyError, TypeError, ValueError):
            hard_violation_count = float("inf")
        explicitly_feasible = (
            metrics.get("hard_constraint_feasible") is True
            and hard_violation_count == 0
        )
        return (
            float(explicitly_feasible),
            -hard_violation_count,
            -_num(metrics.get("rule_critical_violation_count")),
            -float(bool(metrics.get("has_critical_conflict", False))),
            -_num(metrics.get("rule_violation_count")),
            -_num(metrics.get("traffic_conflict_count")),
            -_num(metrics.get("energy_risk_score")),
            _completion_rate(metrics),
            _plan_score(plan),
        )

    return deepcopy(max(candidates, key=key))


def _regeneration_integrity_failures(
    generated_result: dict[str, Any] | Any,
) -> list[str]:
    """Detect evidence-context failures that invalidate a regenerated round."""

    if not isinstance(generated_result, dict):
        return []
    forbidden = {
        "validation_context_incomplete",
        "unknown_robot_assignment",
        "charging_resource_missing",
    }
    observed: set[str] = set()
    for plan in generated_result.get("scored_plans", []):
        if not isinstance(plan, dict):
            continue
        metrics = plan.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for violation in metrics.get("hard_violations", []):
            if not isinstance(violation, dict):
                continue
            code = str(violation.get("code") or violation.get("violation_type") or "")
            if code in forbidden:
                observed.add(code)
    return sorted(observed)


def _is_quality_improvement(
    current_gate: dict[str, Any],
    proposed_gate: dict[str, Any],
    current_plan: dict[str, Any],
    proposed_plan: dict[str, Any],
    config: OptimizationLoopConfig,
) -> bool:
    levels = {"rejected": 0, "poor": 1, "acceptable": 2, "good": 3, "excellent": 4}
    current_level = levels.get(str(current_gate.get("quality_level")), 0)
    proposed_level = levels.get(str(proposed_gate.get("quality_level")), 0)
    if proposed_level != current_level:
        return proposed_level > current_level
    current_hard = len(current_gate.get("hard_violations", []))
    proposed_hard = len(proposed_gate.get("hard_violations", []))
    if proposed_hard != current_hard:
        return proposed_hard < current_hard
    current_risk = _gate_risk(current_gate)
    proposed_risk = _gate_risk(proposed_gate)
    if proposed_risk < current_risk - 0.05:
        return True
    return _base_score(proposed_plan) >= _base_score(current_plan) + config.min_score_improvement


def _gate_risk(gate: dict[str, Any]) -> float:
    metrics = gate.get("observed_metrics", {}) if isinstance(gate.get("observed_metrics"), dict) else {}
    return (
        _num(metrics.get("rule_critical_violation_count")) * 10
        + _num(metrics.get("rule_violation_count"))
        + _num(metrics.get("traffic_conflict_count")) * 0.2
        + _num(metrics.get("energy_risk_score"))
        + max(0.0, 1.0 - _num(metrics.get("completion_rate"))) * 5
    )


def _completion_rate(metrics: dict[str, Any]) -> float:
    explicit = metrics.get("completion_rate")
    if explicit is not None:
        return _num(explicit)
    assigned = _num(metrics.get("assigned_task_count"))
    unassigned = _num(metrics.get("unassigned_task_count"))
    return assigned / max(assigned + unassigned, 1.0)


def _apply_advice_to_candidates(
    candidates: list[dict[str, Any]],
    advice: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    adjusted: list[dict[str, Any]] = []
    adjustment_rows: list[dict[str, Any]] = []
    objectives = advice.get("score_adjustments", []) if isinstance(advice.get("score_adjustments"), list) else []
    directives = advice.get("directives", []) if isinstance(advice.get("directives"), list) else []

    for plan in candidates:
        copy = deepcopy(plan)
        metrics = copy.setdefault("metrics", {})
        base_score = _base_score(copy)
        plan_adjustments: list[dict[str, Any]] = []
        for objective in objectives:
            if not isinstance(objective, dict):
                continue
            item = _objective_adjustment(copy, objective)
            if item:
                plan_adjustments.append(item)
        for directive in directives:
            if not isinstance(directive, dict):
                continue
            item = _directive_adjustment(copy, directive)
            if item:
                plan_adjustments.append(item)

        total_delta = _clip(sum(item["score_adjustment"] for item in plan_adjustments), -0.20, 0.20)
        adjusted_score = _clip(base_score + total_delta, 0.0, 1.0)
        metrics["base_score"] = round(base_score, 4)
        metrics["llm_adjusted_score"] = round(adjusted_score, 4)
        metrics["score_delta"] = round(total_delta, 4)
        metrics["changed_by_llm"] = bool(total_delta)
        metrics["llm_influence_summary"] = _influence_summary(plan_adjustments)
        metrics["optimization_strategy"] = "llm_guided_weighted_rerank"
        copy["total_score"] = round(adjusted_score, 4)
        adjusted.append(copy)
        for item in plan_adjustments:
            adjustment_rows.append(
                {
                    "plan_id": copy.get("plan_id"),
                    "agent_name": "LLMOptimizationAdvisor",
                    "target_plan_id": copy.get("plan_id"),
                    **item,
                }
            )
    adjusted.sort(key=lambda item: _plan_score(item), reverse=True)
    return adjusted, adjustment_rows


def _objective_adjustment(plan: dict[str, Any], objective: dict[str, Any]) -> dict[str, Any] | None:
    objective_name = str(objective.get("objective", ""))
    delta = _clip(_num(objective.get("delta")), 0.0, 0.20)
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    if "traffic" in objective_name:
        conflicts = _num(metrics.get("traffic_conflict_count"))
        score = _num(metrics.get("traffic_safety_score") or metrics.get("game_traffic_safety_score") or 1.0)
        adjustment = delta * (score - 0.5) - min(conflicts * 0.015, 0.08)
    elif "energy" in objective_name:
        risk = _num(metrics.get("energy_risk_score"))
        score = _num(metrics.get("energy_safety_score") or metrics.get("game_energy_safety_score") or 1.0)
        adjustment = delta * (score - 0.5) - min(risk * 0.02, 0.08)
    elif "rule" in objective_name:
        violations = _num(metrics.get("rule_violation_count")) + _num(metrics.get("rule_critical_violation_count")) * 2
        score = _num(metrics.get("rule_compliance_score") or metrics.get("game_rule_compliance_score") or 1.0)
        adjustment = delta * (score - 0.5) - min(violations * 0.025, 0.10)
    elif "deadline" in objective_name or "order" in objective_name:
        score = _num(metrics.get("deadline_satisfaction_score") or metrics.get("order_fulfillment_score") or 0.7)
        adjustment = delta * (score - 0.5)
    else:
        return None
    adjustment = round(_clip(adjustment, -0.10, 0.10), 4)
    return {
        "objective": objective_name or "unknown",
        "position": "suggest" if adjustment >= 0 else "oppose",
        "risk_level": "high" if adjustment < -0.05 else "medium" if adjustment < 0 else "low",
        "score_adjustment": adjustment,
        "reason": objective.get("reason") or "LLMOptimizationAdvisor objective adjustment",
        "evidence": {"metrics": metrics},
    }


def _directive_adjustment(plan: dict[str, Any], directive: dict[str, Any]) -> dict[str, Any] | None:
    action = str(directive.get("action", ""))
    strength = _clip(_num(directive.get("strength")), 0.0, 0.20)
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    adjustment = 0.0
    objective = "directive"
    if action == "penalize_low_battery_long_distance_assignment":
        objective = "energy_safety"
        adjustment = -min(strength, 0.10) if _num(metrics.get("energy_low_battery_robot_count")) > 0 else min(strength / 2, 0.05)
    elif action == "increase_traffic_safety_weight":
        objective = "traffic_safety"
        adjustment = -min(strength, 0.10) if _num(metrics.get("traffic_conflict_count")) > 0 else min(strength / 2, 0.05)
    elif action == "increase_rule_compliance_weight":
        objective = "rule_compliance"
        violations = _num(metrics.get("rule_violation_count")) + _num(metrics.get("rule_critical_violation_count"))
        adjustment = -min(strength, 0.10) if violations > 0 else min(strength / 2, 0.05)
    elif action in {"keep_algorithmic_best_plan", "no_action"}:
        return None
    else:
        return None
    adjustment = round(_clip(adjustment, -0.10, 0.10), 4)
    return {
        "objective": objective,
        "position": "suggest" if adjustment >= 0 else "oppose",
        "risk_level": "high" if adjustment < -0.05 else "medium" if adjustment < 0 else "low",
        "score_adjustment": adjustment,
        "reason": directive.get("reason") or action,
        "evidence": {"action": action, "strength": strength},
    }


def _empty_advice(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "advisor_source": "not_called",
        "target_plan_id": plan.get("plan_id"),
        "quality_problem": "none",
        "optimization_goal": "当前方案无需触发大模型优化建议",
        "directives": [],
        "score_adjustments": [],
        "constraints": [],
        "explanation": "质量门控未要求优化，系统保留传统算法最优方案。",
        "llm_success": False,
    }


def _base_score(plan: dict[str, Any]) -> float:
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    return _num(
        metrics.get("canonical_score")
        or metrics.get("game_total_score")
        or metrics.get("base_score")
        or plan.get("total_score")
    )


def _plan_score(plan: dict[str, Any]) -> float:
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    return _num(metrics.get("llm_adjusted_score") or metrics.get("game_total_score") or plan.get("total_score"))


def _score_delta(plan: dict[str, Any]) -> float:
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    return _num(metrics.get("score_delta"))


def _influence_summary(adjustments: list[dict[str, Any]]) -> str:
    if not adjustments:
        return "未产生 LLM 评分修正。"
    positive = [item for item in adjustments if item.get("score_adjustment", 0) > 0]
    negative = [item for item in adjustments if item.get("score_adjustment", 0) < 0]
    return f"正向修正 {len(positive)} 项，风险扣减 {len(negative)} 项；最终仅影响候选方案排序，不绕过算法校验。"


def _num(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _filter_opinions_for_treatment(
    opinions: list[dict[str, Any]],
    treatment: ExperimentTreatment | None,
) -> list[dict[str, Any]]:
    """Apply role ablation to decision inputs while preserving raw artifacts."""

    if treatment is None:
        return list(opinions)
    enabled = set(treatment.enabled_agent_roles)
    objective_roles = {
        "order_priority": "order_priority",
        "robot_resource": "robot_resource",
        "traffic_safety": "traffic_safety",
        "charging_resource": "charging_resource",
        "rule_compliance": "rule_rag",
        "dispatch": "dispatcher",
    }
    agent_roles = {
        "DispatcherAgent": "dispatcher",
        "OrderPriorityAgent": "order_priority",
        "RobotResourceAgent": "robot_resource",
        "TrafficSafetyAgent": "traffic_safety",
        "ChargingResourceAgent": "charging_resource",
        "RuleRAGAgent": "rule_rag",
        "JudgeAgent": "judge",
        "ReportAgent": "report",
    }
    filtered = []
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        if (
            str(opinion.get("agent_name") or "") == "A2ADebateCoordinator"
            and str(opinion.get("objective") or "") == "multi_agent_compromise"
        ):
            compromise = _filter_compromise_opinion_for_treatment(
                opinion,
                treatment,
                enabled,
                agent_roles,
            )
            if compromise is not None:
                filtered.append(compromise)
            continue
        role = str(opinion.get("role") or "")
        if not role:
            role = agent_roles.get(str(opinion.get("agent_name") or ""), "")
        if not role:
            role = objective_roles.get(str(opinion.get("objective") or ""), "")
        if role in enabled:
            filtered.append(opinion)
    return filtered


def _filter_compromise_opinion_for_treatment(
    opinion: dict[str, Any],
    treatment: ExperimentTreatment,
    enabled_roles: set[str],
    agent_roles: dict[str, str],
) -> dict[str, Any] | None:
    """Fail-closed filter for executable Round-2 compromise proposals.

    The coordinator opinion is synthetic, so it has no specialist role of its
    own.  Each contained proposal instead carries immutable provenance written
    by :class:`A2ADebateCoordinator`.  Filtering must happen per proposal: a
    single enabled contribution must not accidentally carry a disabled role's
    action into an ablation treatment.
    """

    if not treatment.directive_execution_enabled:
        return None
    copied = deepcopy(opinion)
    metadata = copied.get("metadata")
    if not isinstance(metadata, dict):
        return None

    accepted: dict[str, list[dict[str, Any]]] = {
        "optimization_directives": [],
        "optimization_actions": [],
    }
    rejected: list[dict[str, Any]] = []
    for proposal_kind in accepted:
        proposals = metadata.get(proposal_kind, [])
        if not isinstance(proposals, list):
            rejected.append(
                {
                    "proposal_kind": proposal_kind,
                    "reason": "proposal_collection_not_list",
                }
            )
            continue
        for index, proposal in enumerate(proposals):
            if not isinstance(proposal, dict):
                rejected.append(
                    {
                        "proposal_kind": proposal_kind,
                        "proposal_index": index,
                        "reason": "proposal_not_mapping",
                    }
                )
                continue
            provenance = proposal.get("debate_provenance")
            if not isinstance(provenance, dict):
                evidence = proposal.get("evidence")
                provenance = (
                    evidence.get("debate_provenance")
                    if isinstance(evidence, dict)
                    else None
                )
            if not isinstance(provenance, dict):
                rejected.append(
                    {
                        "proposal_kind": proposal_kind,
                        "proposal_index": index,
                        "reason": "missing_debate_provenance",
                    }
                )
                continue
            source_agent = str(provenance.get("source_agent_name") or "")
            source_role = str(provenance.get("source_agent_role") or "")
            canonical_role = agent_roles.get(source_agent, "")
            reason = ""
            if not source_agent or not source_role:
                reason = "incomplete_debate_provenance"
            elif canonical_role and canonical_role != source_role:
                reason = "source_agent_role_mismatch"
            elif str(proposal.get("agent") or "") != source_agent:
                reason = "proposal_agent_source_mismatch"
            elif source_role not in enabled_roles:
                reason = "source_role_disabled_by_experiment_treatment"
            if reason:
                rejected.append(
                    {
                        "proposal_kind": proposal_kind,
                        "proposal_index": index,
                        "source_agent_name": source_agent or None,
                        "source_agent_role": source_role or None,
                        "source_opinion_id": provenance.get("source_opinion_id"),
                        "reason": reason,
                    }
                )
                continue
            accepted[proposal_kind].append(deepcopy(proposal))

    metadata["optimization_directives"] = accepted["optimization_directives"]
    metadata["optimization_actions"] = accepted["optimization_actions"]
    metadata["compromise_execution_filter"] = {
        "directive_execution_enabled": True,
        "enabled_agent_roles": sorted(enabled_roles),
        "accepted_directive_count": len(accepted["optimization_directives"]),
        "accepted_action_count": len(accepted["optimization_actions"]),
        "rejected_proposals": rejected,
    }
    if not accepted["optimization_directives"] and not accepted["optimization_actions"]:
        return None
    return copied
