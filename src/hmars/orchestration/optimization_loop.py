"""Outer optimization loop for LLM-guided, algorithm-validated plan selection."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hmars.algorithms.game_scoring import GameScoringConfig
from hmars.core.config import load_yaml_file
from hmars.core.output_paths import resolve_output_path
from hmars.core.plan_fingerprints import build_execution_fingerprint
from hmars.llm import AgentLLMService
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.orchestration.experiment_treatment import (
    ExperimentTreatment,
    normalize_experiment_treatment,
)
from hmars.orchestration.llm_optimization_advisor import LLMOptimizationAdvisor
from hmars.orchestration.optimization_action import parse_optimization_actions
from hmars.orchestration.optimization_directive import (
    ContextualParameterValidator,
    OptimizationDirective,
    ParameterValidator,
)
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
        workflow_phase: str = "primary",
        optimization_session_id: str | None = None,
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
        advisor_proposal_registry: list[dict[str, Any]] = []
        advisor_compatibility_proposal_registry: list[dict[str, Any]] = []
        advisor_invocation_count = 0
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
        optimization_requested = bool(
            initial_gate.get("should_optimize")
            or has_executable_agent_guidance
        )
        if optimization_requested and not candidates:
            stopped_reason = "optimization_skipped_no_candidates"
        elif optimization_requested and max_rounds <= 0:
            stopped_reason = (
                "optimization_disabled_by_treatment"
                if treatment is not None
                else "max_optimization_rounds_zero"
            )
        if (
            optimization_requested
            and candidates
            and max_rounds > 0
        ):
            stopped_reason = "max_optimization_rounds_reached"
            for round_number in range(1, max_rounds + 1):
                previous_candidates = final_candidates
                source_plan_id = final_best.get("plan_id")
                if treatment is None or treatment.optimization_advisor_enabled:
                    latest_advice = LLMOptimizationAdvisor(self.llm_service).advise(
                        user_goal,
                        final_best,
                        current_gate,
                        final_candidates,
                        effective_opinions,
                    )
                    advisor_invocation_count += 1
                else:
                    latest_advice = _empty_advice(final_best)
                    latest_advice["advisor_source"] = "disabled_by_experiment_treatment"
                latest_advice = _bind_advisor_proposals(
                    latest_advice,
                    run_id=run_id,
                    round_number=round_number,
                    formal_treatment=treatment is not None,
                )
                latest_advice = _merge_agent_guidance(
                    latest_advice,
                    effective_opinions,
                    # A preregistered treatment may execute only the explicit,
                    # provenance-bound proposals declared by that treatment.
                    # The historical heuristic synthesis is retained solely
                    # for non-experimental backwards compatibility.
                    synthesize_legacy=treatment is None,
                )
                advice_history.append({"round": round_number, **deepcopy(latest_advice)})
                profile = _optimization_profile(
                    latest_advice,
                    current_gate,
                    round_number,
                    self.config.max_deep_evaluation_top_k,
                    run_id,
                    treatment,
                    candidate_plans=final_candidates,
                    current_plan=final_best,
                )
                validated_executable_proposal_count = len(
                    profile.get("accepted_parameter_directives", [])
                ) + len(profile.get("structural_actions", []))
                generated_result: dict[str, Any] = {}
                regenerated = False
                regeneration_integrity_failures: list[str] = []
                optimization_scope = OptimizationScope.from_profile(profile)
                cache_snapshot = self.tool_chain_runner.cache_snapshot() if self.tool_chain_runner is not None else {}
                regeneration_skipped_reason = None
                selection_locked_reason = None
                if (
                    self.tool_chain_runner is not None
                    and (treatment is None or treatment.regeneration_enabled)
                    and (
                        treatment is None
                        or validated_executable_proposal_count > 0
                    )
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
                            guidance_consumed = _accepted_guidance_was_consumed(
                                profile, generated_result
                            )
                            final_candidates = _version_regenerated_plans(
                                regenerated_plans,
                                run_id,
                                round_number,
                                optimization_phase=(
                                    f"{workflow_phase}:{optimization_scope.value}"
                                ),
                                optimization_content={
                                    "optimization_session_id": optimization_session_id,
                                    "source_plan_id": source_plan_id,
                                    "profile": profile,
                                },
                                previous_candidates=previous_candidates,
                                generated_by_agent_directives=guidance_consumed,
                            )
                            regenerated = True
                elif (
                    treatment is not None
                    and validated_executable_proposal_count <= 0
                ):
                    regeneration_skipped_reason = (
                        "no_validated_executable_proposals"
                    )
                    selection_locked_reason = (
                        "formal_zero_proposal_preserve_current_plan"
                    )

                formal_zero_proposal = bool(
                    treatment is not None
                    and validated_executable_proposal_count <= 0
                )
                if formal_zero_proposal:
                    # A formal experimental round with no validated proposal
                    # is a registered no-op.  Re-ranking the pre-existing
                    # candidate pool here would silently change the Judge/current
                    # plan without an intervention and contaminate every
                    # treatment-effect claim.
                    ranked_candidates = deepcopy(final_candidates)
                    round_adjustments = []
                elif treatment is not None and treatment.freeze_evaluation_weights:
                    ranked_candidates = deepcopy(final_candidates)
                    round_adjustments = []
                else:
                    ranked_candidates, round_adjustments = _apply_advice_to_candidates(
                        final_candidates,
                        latest_advice,
                    )
                score_adjustments.extend({"round": round_number, **item} for item in round_adjustments)
                proposed_best = (
                    deepcopy(final_best)
                    if formal_zero_proposal
                    else _select_best_candidate(ranked_candidates, final_best)
                )
                regenerated_candidate_summary = _summarize_regenerated_candidates(
                    previous_candidates,
                    ranked_candidates,
                )
                proposed_gate = (
                    deepcopy(current_gate)
                    if formal_zero_proposal
                    else self.quality_gate.evaluate(
                        proposed_best,
                        ranked_candidates,
                        generated_result.get(
                            "game_scoring_summary", game_summary or {}
                        ),
                    )
                )
                adopted = bool(
                    not formal_zero_proposal
                    and _is_quality_improvement(
                        current_gate,
                        proposed_gate,
                        final_best,
                        proposed_best,
                        self.config,
                    )
                )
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
                proposal_causality = _build_round_proposal_causality(
                    profile,
                    generated_result,
                    regenerated_candidate_summary,
                    round_number=round_number,
                    regenerated=regenerated,
                    adopted=adopted,
                    round_proposed_winner_id=proposed_best.get("plan_id"),
                    adopted_plan_id=(
                        final_best.get("plan_id") if adopted else None
                    ),
                )
                round_advisor_registry = _finalize_advisor_proposal_registry(
                    latest_advice.get("advisor_proposal_registry", []),
                    proposal_causality,
                )
                round_compatibility_registry = (
                    _finalize_advisor_proposal_registry(
                        latest_advice.get(
                            "advisor_compatibility_proposal_registry", []
                        ),
                        proposal_causality,
                    )
                )
                latest_advice["advisor_proposal_registry"] = deepcopy(
                    round_advisor_registry
                )
                latest_advice["advisor_compatibility_proposal_registry"] = (
                    deepcopy(round_compatibility_registry)
                )
                advice_history[-1]["advisor_proposal_registry"] = deepcopy(
                    round_advisor_registry
                )
                advice_history[-1][
                    "advisor_compatibility_proposal_registry"
                ] = deepcopy(round_compatibility_registry)
                advisor_proposal_registry.extend(round_advisor_registry)
                advisor_compatibility_proposal_registry.extend(
                    round_compatibility_registry
                )
                rounds.append(
                    {
                        "round": round_number,
                        "stage": "multi_agent_llm_guided_regeneration" if regenerated else "bounded_rerank_fallback",
                        "advisor_source": latest_advice.get("advisor_source"),
                        "legacy_agent_guidance_synthesis": latest_advice.get(
                            "legacy_agent_guidance_synthesis"
                        ),
                        "advisor_proposal_registry": round_advisor_registry,
                        "advisor_compatibility_proposal_registry": (
                            round_compatibility_registry
                        ),
                        "directives": latest_advice.get("directives", []),
                        "translated_parameters": profile.get("translated_parameters", []),
                        "formal_parameter_baseline_policy": profile.get(
                            "formal_parameter_baseline_policy"
                        ),
                        "accepted_parameter_directives": profile.get("accepted_parameter_directives", []),
                        "rejected_parameter_directives": profile.get("rejected_parameter_directives", []),
                        "accepted_structural_actions": profile.get("structural_actions", []),
                        "rejected_structural_actions": profile.get("rejected_structural_actions", []),
                        "structural_action_report": generated_result.get("structural_action_report", {}),
                        "optimization_scope": optimization_scope.value,
                        "workflow_phase": workflow_phase,
                        "optimization_session_id": optimization_session_id,
                        "source_plan_id": source_plan_id,
                        "recomputed_stages": list(optimization_scope.stages),
                        "candidate_count": len(ranked_candidates),
                        "regenerated_candidate_count": len(ranked_candidates) if regenerated else 0,
                        "regeneration_integrity_failures": regeneration_integrity_failures,
                        "validated_executable_proposal_count": (
                            validated_executable_proposal_count
                        ),
                        "regeneration_skipped_reason": (
                            regeneration_skipped_reason
                        ),
                        "selection_locked_reason": selection_locked_reason,
                        "reranked_candidate_count": len(ranked_candidates),
                        # ``round_proposed_winner_id`` is the candidate selected
                        # after re-ranking.  It must not be confused with the
                        # candidate targeted or mutated by any one proposal.
                        "round_proposed_winner_id": proposed_best.get(
                            "plan_id"
                        ),
                        "proposed_plan_id": proposed_best.get("plan_id"),
                        "proposed_plan_id_semantics": (
                            "deprecated_alias_of_round_proposed_winner_id"
                        ),
                        "proposed_rerank_winner_id": proposed_best.get("plan_id"),
                        "regenerated_candidate_summary": regenerated_candidate_summary,
                        "proposal_causality": proposal_causality,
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
        causal_rows = [
            item
            for round_item in rounds[1:]
            for item in round_item.get("proposal_causality", [])
            if isinstance(item, dict)
        ]
        guidance_change_flags = _guidance_change_flags(causal_rows)
        real_advice_applied = guidance_change_flags["llm"]
        algorithmic_advice_applied = guidance_change_flags["algorithmic"]
        agent_guidance_applied = guidance_change_flags["agent"]
        latest_advice["advice_history"] = advice_history
        latest_advice["agent_guidance"] = _agent_guidance_summary(effective_opinions)

        advisor_registry_status = _advisor_registry_status(
            treatment=treatment,
            advisor_invocation_count=advisor_invocation_count,
            registry=advisor_proposal_registry,
        )

        trace = {
            "run_id": run_id,
            "workflow_phase": workflow_phase,
            "optimization_session_id": optimization_session_id,
            "created_at": utc_now_str(),
            "max_optimization_rounds": max_rounds,
            "experiment_treatment": (
                treatment.model_dump(mode="json") if treatment is not None else None
            ),
            "rounds": rounds,
            "proposal_causality": [
                item
                for round_item in rounds[1:]
                for item in round_item.get("proposal_causality", [])
                if isinstance(item, dict)
            ],
            "advisor_proposal_registry": advisor_proposal_registry,
            "advisor_compatibility_proposal_registry": (
                advisor_compatibility_proposal_registry
            ),
            "advisor_proposal_registry_status": advisor_registry_status,
            "advisor_proposal_registry_hash": _stable_digest(
                advisor_proposal_registry
            ),
            "initial_plan_id": current_best.get("plan_id"),
            "initial_plan_execution_fingerprint": (
                build_execution_fingerprint(current_best)
            ),
            "initial_quality_level": initial_gate.get("quality_level"),
            "final_plan_id": final_best.get("plan_id"),
            "final_plan_execution_fingerprint": (
                build_execution_fingerprint(final_best)
            ),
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
            "optimization_trace_path": self.persist_optimization_trace(trace),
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

    def persist_optimization_trace(
        self,
        trace: dict[str, Any],
        *,
        path: str | Path | None = None,
    ) -> str:
        """Persist the authoritative trace, optionally replacing its draft.

        ``OptimizationLoop`` first records its algorithm-local trace.  The
        coordinator subsequently appends target-reconciliation failures and
        source/child proposal lineage.  Reusing the original path prevents a
        stale standalone artifact from diverging from the workflow state.
        """

        if path is None:
            return self._save("optimization_trace", trace)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as file:
            json.dump(to_jsonable(trace), file, ensure_ascii=False, indent=2)
        return str(target)

    def _save(self, kind: str, payload: dict[str, Any]) -> str:
        target_dir = resolve_output_path(self.output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        path = target_dir / f"{kind}_{timestamp}.json"
        with path.open("w", encoding="utf-8") as file:
            json.dump(to_jsonable(payload), file, ensure_ascii=False, indent=2)
        return str(path)


def _merge_agent_guidance(
    advice: dict[str, Any],
    opinions: list[dict[str, Any]],
    *,
    synthesize_legacy: bool = True,
) -> dict[str, Any]:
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
    agents_with_executable_guidance = {
        str(item.get("agent")) for item in parameter_directives
    } | {str(item.get("agent")) for item in structural_actions}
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
                agents_with_executable_guidance.add(str(directive.get("agent")))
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
                agents_with_executable_guidance.add(str(action.get("agent")))
    if synthesize_legacy:
        for item in _agent_guidance_summary(opinions):
            if str(item.get("agent_name")) in agents_with_executable_guidance:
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
        merged["legacy_agent_guidance_synthesis"] = "enabled_legacy_compatibility"
    else:
        merged["legacy_agent_guidance_synthesis"] = (
            "disabled_by_experiment_treatment"
        )
    merged["directives"] = directives
    merged["score_adjustments"] = adjustments
    merged["optimization_directives"] = parameter_directives
    merged["optimization_actions"] = structural_actions
    return merged


def _version_regenerated_plans(
    plans: list[dict[str, Any]],
    run_id: str,
    round_number: int,
    *,
    optimization_phase: str = "algorithm_regeneration",
    optimization_content: dict[str, Any] | None = None,
    previous_candidates: list[dict[str, Any]] | None = None,
    generated_by_agent_directives: bool = False,
) -> list[dict[str, Any]]:
    """Give regenerated candidates deterministic, content-bound versions.

    A run/round token alone is insufficient: retries or distinct incremental
    phases inside the same run can otherwise overwrite one another.  The
    version digest therefore binds the full run identity, round, phase,
    executable profile, candidate lineage, and semantic plan content.
    """

    versioned = []
    content_hash = _stable_digest(
        _stable_optimization_content(optimization_content or {})
    )
    previous = [
        item
        for item in (previous_candidates or [])
        if isinstance(item, dict)
    ]
    for plan in plans:
        if not isinstance(plan, dict):
            continue
        item = deepcopy(plan)
        metrics = item.setdefault("metrics", {})
        lineage_id = _candidate_lineage_id(item)
        parent = _match_lineage_candidate(item, previous)
        parent_plan_id = parent.get("plan_id") if isinstance(parent, dict) else None
        semantic_hash = _stable_digest(_semantic_plan_content(item))
        version_hash = _stable_digest(
            {
                "run_id": str(run_id),
                "optimization_round": int(round_number),
                "optimization_phase": str(optimization_phase),
                "optimization_content_hash": content_hash,
                "candidate_lineage_id": lineage_id,
                "semantic_plan_hash": semantic_hash,
            }
        )
        item["plan_id"] = (
            f"{lineage_id}__opt_r{round_number}_{version_hash[:12]}"
        )
        metrics["base_plan_id"] = lineage_id
        metrics["candidate_lineage_id"] = lineage_id
        metrics["parent_plan_id"] = parent_plan_id
        metrics["optimization_round"] = round_number
        metrics["optimization_phase"] = str(optimization_phase)
        metrics["optimization_session_id"] = (
            (optimization_content or {}).get("optimization_session_id")
        )
        metrics["optimization_source_plan_id"] = (
            (optimization_content or {}).get("source_plan_id")
        )
        metrics["optimization_content_hash"] = content_hash
        metrics["semantic_plan_hash"] = semantic_hash
        metrics["plan_version_hash"] = version_hash
        metrics["generated_by_agent_directives"] = bool(
            generated_by_agent_directives
        )
        versioned.append(item)
    return versioned


def _summarize_regenerated_candidates(
    before_candidates: list[dict[str, Any]],
    after_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist compact before/after evidence even when a round is rejected."""

    before_by_id = {
        str(item.get("plan_id") or ""): item
        for item in before_candidates
        if isinstance(item, dict)
    }
    before_by_lineage: dict[str, list[dict[str, Any]]] = {}
    for item in before_candidates:
        if isinstance(item, dict):
            before_by_lineage.setdefault(
                _candidate_lineage_id(item), []
            ).append(item)
    metric_names = (
        "game_total_score",
        "deadline_satisfaction_score",
        "path_efficiency_score",
        "traffic_safety_score",
        "energy_safety_score",
        "charging_efficiency_score",
        "load_balance_score",
        "rule_compliance_score",
        "traffic_conflict_count",
        "energy_risk_score",
        "path_failed_count",
    )
    rows: list[dict[str, Any]] = []
    for after in after_candidates:
        if not isinstance(after, dict):
            continue
        after_metrics = (
            after.get("metrics", {})
            if isinstance(after.get("metrics"), dict)
            else {}
        )
        base_id = _candidate_lineage_id(after)
        parent_plan_id = str(after_metrics.get("parent_plan_id") or "")
        before = before_by_id.get(parent_plan_id) if parent_plan_id else None
        match_basis = "parent_plan_id" if before is not None else None
        if before is None:
            before = before_by_id.get(base_id)
            match_basis = "base_plan_id" if before is not None else None
        if before is None:
            lineage_matches = before_by_lineage.get(base_id, [])
            strategy = str(after.get("strategy_name") or "")
            strategy_matches = [
                item
                for item in lineage_matches
                if str(item.get("strategy_name") or "") == strategy
            ]
            choices = strategy_matches or lineage_matches
            if len(choices) == 1:
                before = choices[0]
                match_basis = "candidate_lineage_id"
        before_metrics = (
            before.get("metrics", {})
            if isinstance(before, dict) and isinstance(before.get("metrics"), dict)
            else {}
        )
        before_fingerprint = _candidate_assignment_fingerprint(before)
        after_fingerprint = _candidate_assignment_fingerprint(after)
        deltas: dict[str, float] = {}
        for name in metric_names:
            if name not in before_metrics or name not in after_metrics:
                continue
            try:
                delta = float(after_metrics[name]) - float(before_metrics[name])
            except (TypeError, ValueError):
                continue
            if abs(delta) > 1e-9:
                deltas[name] = round(delta, 6)
        before_score = _base_score(before) if isinstance(before, dict) else None
        after_score = _base_score(after)
        before_content_hash = (
            _stable_digest(_semantic_plan_content(before))
            if isinstance(before, dict)
            else None
        )
        after_content_hash = _stable_digest(_semantic_plan_content(after))
        rows.append(
            {
                "base_plan_id": base_id,
                "candidate_lineage_id": after_metrics.get(
                    "candidate_lineage_id", base_id
                ),
                "parent_plan_id": after_metrics.get("parent_plan_id"),
                "optimization_phase": after_metrics.get("optimization_phase"),
                "optimization_session_id": after_metrics.get(
                    "optimization_session_id"
                ),
                "optimization_content_hash": after_metrics.get(
                    "optimization_content_hash"
                ),
                "semantic_plan_hash": after_metrics.get("semantic_plan_hash"),
                "plan_version_hash": after_metrics.get("plan_version_hash"),
                "before_plan_id": (
                    before.get("plan_id") if isinstance(before, dict) else None
                ),
                "regenerated_plan_id": after.get("plan_id"),
                "strategy_name": after.get("strategy_name"),
                "before_candidate_found": before is not None,
                "before_match_basis": match_basis,
                "before_assignment_fingerprint": before_fingerprint,
                "after_assignment_fingerprint": after_fingerprint,
                "assignment_changed": bool(
                    before_fingerprint
                    and after_fingerprint
                    and before_fingerprint != after_fingerprint
                ),
                "before_semantic_plan_hash": before_content_hash,
                "after_semantic_plan_hash": after_content_hash,
                "plan_content_changed": bool(
                    before_content_hash
                    and before_content_hash != after_content_hash
                ),
                "before_score": (
                    round(before_score, 4) if before_score is not None else None
                ),
                "after_score": round(after_score, 4),
                "score_delta": (
                    round(after_score - before_score, 4)
                    if before_score is not None
                    else None
                ),
                "before_hard_feasible": before_metrics.get(
                    "hard_constraint_feasible"
                ),
                "after_hard_feasible": after_metrics.get(
                    "hard_constraint_feasible"
                ),
                "before_hard_violation_count": before_metrics.get(
                    "hard_violation_count"
                ),
                "after_hard_violation_count": after_metrics.get(
                    "hard_violation_count"
                ),
                "metric_deltas": deltas,
            }
        )
    return rows


def _candidate_lineage_id(plan: dict[str, Any]) -> str:
    metrics = plan.get("metrics") if isinstance(plan.get("metrics"), dict) else {}
    recorded = (
        metrics.get("candidate_lineage_id")
        or metrics.get("base_plan_id")
    )
    if recorded:
        return str(recorded)
    plan_id = str(plan.get("plan_id") or "candidate")
    return plan_id.split("__opt_r", 1)[0]


def _match_lineage_candidate(
    candidate: dict[str, Any],
    previous_candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    lineage_id = _candidate_lineage_id(candidate)
    matches = [
        item
        for item in previous_candidates
        if _candidate_lineage_id(item) == lineage_id
    ]
    if len(matches) <= 1:
        return matches[0] if matches else None
    strategy = str(candidate.get("strategy_name") or "")
    strategy_matches = [
        item
        for item in matches
        if str(item.get("strategy_name") or "") == strategy
    ]
    return strategy_matches[0] if len(strategy_matches) == 1 else None


def _semantic_plan_content(plan: dict[str, Any]) -> dict[str, Any]:
    """Return schedule semantics without volatile identity/artifact fields."""

    fields = (
        "plan_scope",
        "strategy_name",
        "assignments",
        "task_records",
        "robot_schedules",
        "charging_actions",
        "wave_ids",
    )
    content = {
        key: deepcopy(plan.get(key))
        for key in fields
        if key in plan
    }
    return _drop_non_semantic_fields(content)


def _stable_optimization_content(value: dict[str, Any]) -> Any:
    """Remove audit-only values from the executable profile identity."""

    ignored = {
        "run_id",
        "optimization_round",
        "save_artifacts",
        "reason",
        "expected_effect",
        "confidence",
        "evidence",
        "debate_provenance",
        "source_opinion_id",
        "opinion_id",
        "message_id",
        "created_at",
        "updated_at",
        "translated_parameters",
        "accepted_parameter_directives",
        "rejected_parameter_directives",
        "rejected_structural_actions",
    }

    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {
                str(key): clean(child)
                for key, child in sorted(item.items(), key=lambda pair: str(pair[0]))
                if str(key) not in ignored
                and not str(key).endswith("_path")
            }
        if isinstance(item, list):
            return [clean(child) for child in item]
        if isinstance(item, tuple):
            return [clean(child) for child in item]
        return item

    return clean(value)


def _drop_non_semantic_fields(value: Any) -> Any:
    ignored = {
        "plan_id",
        "reason",
        "description",
        "metadata",
        "created_at",
        "updated_at",
    }
    if isinstance(value, dict):
        return {
            key: _drop_non_semantic_fields(child)
            for key, child in value.items()
            if str(key) not in ignored
        }
    if isinstance(value, list):
        return [_drop_non_semantic_fields(child) for child in value]
    if isinstance(value, tuple):
        return [_drop_non_semantic_fields(child) for child in value]
    return value


def _stable_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_ADVISOR_PROPOSAL_COLLECTIONS = (
    ("optimization_directives", "optimization_directive"),
    ("score_adjustments", "score_adjustment"),
    ("directives", "legacy_directive"),
)
_ADVISOR_PROPOSAL_AUDIT_FIELDS = {
    "proposal_id",
    "upstream_proposal_id",
    "upstream_evidence_proposal_id",
    "proposal_namespace",
    "proposal_semantic_hash",
    "advisor_proposal_kind",
    "advisor_source",
    "proposal_origin",
    "authorship",
    "llm_authored",
    "source_agent_llm_source",
    "declared_index",
    "lifecycle_closed",
    "lifecycle_status",
}


def _bind_advisor_proposals(
    advice: dict[str, Any],
    *,
    run_id: str,
    round_number: int,
    formal_treatment: bool,
) -> dict[str, Any]:
    """Replace untrusted Advisor IDs with stable, semantic-bound identities.

    The binding occurs before Agent proposals are merged and before any
    ParameterValidator call.  An upstream ID is retained for audit only and is
    never used as the executable or causal identity.
    """

    copied = deepcopy(advice)
    advisor_source = str(copied.get("advisor_source") or "unknown")
    target_plan_id = copied.get("target_plan_id")
    run_namespace = _stable_digest({"run_id": str(run_id)})[:12]
    registry: list[dict[str, Any]] = []
    compatibility_registry: list[dict[str, Any]] = []
    duplicate_counts: dict[tuple[str, str], int] = {}
    declared_index = 0

    for collection, proposal_kind in _ADVISOR_PROPOSAL_COLLECTIONS:
        values = copied.get(collection, [])
        if not isinstance(values, list):
            continue
        bound_values: list[Any] = []
        for raw in values:
            if not isinstance(raw, dict):
                bound_values.append(deepcopy(raw))
                continue
            declared_index += 1
            row = deepcopy(raw)
            evidence = row.get("evidence")
            evidence = deepcopy(evidence) if isinstance(evidence, dict) else {}
            upstream_proposal_id = row.get("proposal_id")
            upstream_evidence_proposal_id = evidence.get("proposal_id")
            semantic_payload = {
                "proposal_kind": proposal_kind,
                "target_plan_id": target_plan_id,
                "payload": _advisor_semantic_payload(row),
            }
            semantic_hash = _stable_digest(semantic_payload)
            duplicate_key = (proposal_kind, semantic_hash)
            occurrence = duplicate_counts.get(duplicate_key, 0) + 1
            duplicate_counts[duplicate_key] = occurrence
            proposal_id = (
                f"advisor::{run_namespace}::r{int(round_number):03d}::"
                f"{proposal_kind}::{semantic_hash[:20]}::{occurrence:02d}"
            )
            llm_authored = advisor_source == "real_api"
            authorship = (
                "llm_optimization_advisor"
                if llm_authored
                else "deterministic_algorithmic_optimization_advisor"
            )
            provenance = {
                "proposal_id": proposal_id,
                "upstream_proposal_id": upstream_proposal_id,
                "upstream_evidence_proposal_id": (
                    upstream_evidence_proposal_id
                ),
                "proposal_namespace": "optimization_advisor",
                "proposal_semantic_hash": semantic_hash,
                "advisor_proposal_kind": proposal_kind,
                "advisor_source": advisor_source,
                "proposal_origin": "optimization_advisor",
                "authorship": authorship,
                "llm_authored": llm_authored,
                "source_agent_llm_source": advisor_source,
            }
            row.update(provenance)
            evidence.update(provenance)
            row["evidence"] = evidence
            bound_values.append(row)

            registry_row = {
                **provenance,
                "round": int(round_number),
                "collection": collection,
                "target_plan_id": target_plan_id,
                "declared_index": declared_index,
                "formal_lifecycle_scope": bool(
                    not formal_treatment
                    or proposal_kind == "optimization_directive"
                ),
                "lifecycle_closed": False,
                "lifecycle_status": "declared_before_validation",
            }
            if formal_treatment and proposal_kind != "optimization_directive":
                registry_row["lifecycle_status"] = (
                    "compatibility_translation_disabled_by_experiment_treatment"
                )
                compatibility_registry.append(registry_row)
            else:
                registry.append(registry_row)
        copied[collection] = bound_values

    copied["advisor_proposal_registry"] = registry
    copied["advisor_compatibility_proposal_registry"] = compatibility_registry
    copied["advisor_proposal_registry_status"] = (
        "proposals_declared" if registry else "no_explicit_advisor_proposals"
    )
    return copied


def _advisor_semantic_payload(value: Any) -> Any:
    """Remove only identity/audit fields while retaining proposal semantics."""

    if isinstance(value, dict):
        return {
            str(key): _advisor_semantic_payload(child)
            for key, child in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key) not in _ADVISOR_PROPOSAL_AUDIT_FIELDS
        }
    if isinstance(value, list):
        return [_advisor_semantic_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_advisor_semantic_payload(item) for item in value]
    return value


def _finalize_advisor_proposal_registry(
    registry: Any,
    proposal_causality: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Close each registry row against exactly one trusted causal outcome."""

    causal_by_id: dict[str, list[dict[str, Any]]] = {}
    for raw in proposal_causality:
        if not isinstance(raw, dict) or not raw.get("proposal_id"):
            continue
        causal_by_id.setdefault(str(raw["proposal_id"]), []).append(raw)
    finalized: list[dict[str, Any]] = []
    for raw in registry if isinstance(registry, list) else []:
        if not isinstance(raw, dict):
            continue
        row = deepcopy(raw)
        outcomes = causal_by_id.get(str(row.get("proposal_id") or ""), [])
        if len(outcomes) == 1:
            outcome = outcomes[0]
            row.update(
                {
                    "lifecycle_closed": True,
                    "lifecycle_status": outcome.get("causal_status"),
                    "accepted": outcome.get("accepted") is True,
                    "consumed": outcome.get("consumed") is True,
                    "candidate_action_applied": (
                        outcome.get("candidate_action_applied") is True
                    ),
                    "change_observed": outcome.get("change_observed") is True,
                    "adopted": (
                        outcome.get("final_plan_adopted") is True
                        or (
                            "final_plan_adopted" not in outcome
                            and outcome.get("adopted") is True
                        )
                    ),
                    "final_plan_adopted": (
                        outcome.get("final_plan_adopted") is True
                        or (
                            "final_plan_adopted" not in outcome
                            and outcome.get("adopted") is True
                        )
                    ),
                    "round_proposed_winner_id": outcome.get(
                        "round_proposed_winner_id"
                    ),
                    "proposal_target_plan_id": outcome.get(
                        "proposal_target_plan_id"
                    ),
                    "mutated_candidate_plan_id": outcome.get(
                        "mutated_candidate_plan_id"
                    ),
                    "causal_round": outcome.get("round"),
                    "rejected_reason": outcome.get("rejected_reason"),
                }
            )
        elif outcomes:
            row.update(
                {
                    "lifecycle_closed": False,
                    "lifecycle_status": "duplicate_causal_rows",
                    "causal_row_count": len(outcomes),
                }
            )
        else:
            row.update(
                {
                    "lifecycle_closed": False,
                    "lifecycle_status": "missing_causal_row",
                    "causal_row_count": 0,
                }
            )
        finalized.append(row)
    return finalized


def _advisor_registry_status(
    *,
    treatment: ExperimentTreatment | None,
    advisor_invocation_count: int,
    registry: list[dict[str, Any]],
) -> str:
    if treatment is not None and not treatment.optimization_advisor_enabled:
        return "disabled_by_experiment_treatment"
    if advisor_invocation_count <= 0:
        return "optimization_not_triggered"
    if not registry:
        return "no_explicit_advisor_proposals"
    if all(item.get("lifecycle_closed") is True for item in registry):
        return "lifecycle_closed"
    return "lifecycle_incomplete"


def _causal_proposal_changed_plan(row: dict[str, Any]) -> bool:
    """Return true only for a complete, adopted proposal change lifecycle."""

    final_plan_adopted = row.get("final_plan_adopted")
    if final_plan_adopted is None:
        final_plan_adopted = row.get("adopted")
    return bool(
        str(row.get("proposal_id") or "")
        and row.get("accepted") is True
        and row.get("consumed") is True
        and row.get("change_observed") is True
        and final_plan_adopted is True
    )


def _guidance_change_flags(
    causal_rows: list[dict[str, Any]],
) -> dict[str, bool]:
    """Classify only complete causal rows by trusted proposal provenance."""

    applied = [row for row in causal_rows if _causal_proposal_changed_plan(row)]
    return {
        "llm": any(
            row.get("proposal_origin") == "optimization_advisor"
            and row.get("llm_authored") is True
            and row.get("source_agent_llm_source") == "real_api"
            for row in applied
        ),
        "algorithmic": any(
            row.get("proposal_origin") == "optimization_advisor"
            and row.get("llm_authored") is False
            for row in applied
        ),
        "agent": any(
            row.get("proposal_origin") != "optimization_advisor"
            for row in applied
        ),
    }


def _with_proposal_identity(row: dict[str, Any]) -> dict[str, Any]:
    """Promote an evidence-carried proposal ID into the audit row."""

    copied = deepcopy(row)
    evidence = copied.get("evidence")
    if not copied.get("proposal_id") and isinstance(evidence, dict):
        copied["proposal_id"] = evidence.get("proposal_id")
    return copied


def _proposal_origin_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Promote immutable proposal provenance into causal audit rows."""

    evidence = row.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    authorship = row.get("authorship") or evidence.get("authorship")
    llm_authored = (
        row.get("llm_authored")
        if row.get("llm_authored") is not None
        else evidence.get("llm_authored")
    )
    triggered_by_agent_evidence = (
        row.get("triggered_by_agent_evidence")
        if row.get("triggered_by_agent_evidence") is not None
        else evidence.get("triggered_by_agent_evidence")
    )
    source_opinion_hash = row.get("source_opinion_hash") or evidence.get(
        "source_opinion_hash"
    )
    source_candidate_evaluation_hash = row.get(
        "source_candidate_evaluation_hash"
    ) or evidence.get("source_candidate_evaluation_hash")
    return {
        "proposal_origin": row.get("proposal_origin")
        or evidence.get("proposal_origin"),
        # Provenance is fail-closed.  ``unknown`` means that the execution
        # trace cannot prove authorship; it is never inferred from the Agent
        # name or from a run-level LLM mode.
        "authorship": authorship if authorship not in (None, "") else "unknown",
        "llm_authored": (
            llm_authored if isinstance(llm_authored, bool) else "unknown"
        ),
        "source_agent_llm_source": row.get("source_agent_llm_source")
        or evidence.get("source_agent_llm_source"),
        "triggered_by_agent_evidence": (
            triggered_by_agent_evidence
            if isinstance(triggered_by_agent_evidence, bool)
            else "unknown"
        ),
        "source_opinion_hash": source_opinion_hash or "unknown",
        "source_candidate_evaluation_hash": (
            source_candidate_evaluation_hash or "unknown"
        ),
        "parent_proposal_id": row.get("parent_proposal_id")
        or evidence.get("parent_proposal_id"),
        "proposal_namespace": row.get("proposal_namespace")
        or evidence.get("proposal_namespace"),
        "proposal_semantic_hash": row.get("proposal_semantic_hash")
        or evidence.get("proposal_semantic_hash"),
        "advisor_proposal_kind": row.get("advisor_proposal_kind")
        or evidence.get("advisor_proposal_kind"),
        "advisor_source": row.get("advisor_source")
        or evidence.get("advisor_source"),
        "upstream_proposal_id": row.get("upstream_proposal_id")
        or evidence.get("upstream_proposal_id"),
    }


def _build_round_proposal_causality(
    profile: dict[str, Any],
    generated_result: dict[str, Any],
    candidate_summary: list[dict[str, Any]],
    *,
    round_number: int,
    regenerated: bool,
    adopted: bool,
    proposed_plan_id: Any = None,
    adopted_plan_id: Any = None,
    round_proposed_winner_id: Any = None,
) -> list[dict[str, Any]]:
    """Resolve proposal lifecycle facts without claiming individual uplift.

    Parameter proposals are executed together, so an observed candidate delta
    is joint evidence unless a structural executor reports a direct mutation.
    The trace intentionally separates validation, deterministic consumption,
    observed change, and round adoption.
    """

    # ``proposed_plan_id`` was the historical name of the round re-ranking
    # winner.  Keep accepting it at this private compatibility boundary while
    # emitting the unambiguous field below.
    round_winner_id = (
        round_proposed_winner_id
        if round_proposed_winner_id is not None
        else proposed_plan_id
    )
    accepted_parameters = _proposal_rows(
        profile.get("accepted_parameter_directives", [])
    )
    rejected_parameters = _proposal_rows(
        profile.get("rejected_parameter_directives", [])
    )
    schema_structural = _proposal_rows(profile.get("structural_actions", []))
    schema_rejected_structural = _proposal_rows(
        profile.get("rejected_structural_actions", [])
    )
    report = (
        generated_result.get("structural_action_report", {})
        if isinstance(generated_result, dict)
        else {}
    )
    report = report if isinstance(report, dict) else {}
    accepted_structural = _proposal_rows(report.get("accepted", []))
    rejected_structural = _proposal_rows(report.get("rejected", []))

    ids = sorted(
        {
            *accepted_parameters,
            *rejected_parameters,
            *schema_structural,
            *schema_rejected_structural,
            *accepted_structural,
            *rejected_structural,
        }
    )
    if not ids:
        return []
    changed_rows = [
        item
        for item in candidate_summary
        if isinstance(item, dict) and _candidate_summary_changed(item)
    ]
    round_change = bool(changed_rows)
    changed_plan_ids = {
        str(item)
        for item in report.get("changed_plan_ids", [])
        if item is not None
    }
    consumed_ids = {
        proposal_id
        for proposal_id in ids
        if proposal_id in accepted_parameters
        and _parameter_consumed_by_executed_stage(
            accepted_parameters[proposal_id], generated_result
        )
    } | set(accepted_structural)
    rows: list[dict[str, Any]] = []
    for proposal_id in ids:
        parameter_row = accepted_parameters.get(proposal_id)
        rejected_parameter = rejected_parameters.get(proposal_id)
        schema_action = schema_structural.get(proposal_id)
        schema_rejected_action = schema_rejected_structural.get(proposal_id)
        executed_action = accepted_structural.get(proposal_id)
        rejected_action = rejected_structural.get(proposal_id)
        kind = (
            "parameter_directive"
            if parameter_row is not None or rejected_parameter is not None
            else "structural_action"
        )
        accepted = bool(
            parameter_row is not None
            or executed_action is not None
        )
        consumed = proposal_id in consumed_ids
        direct_change = False
        legacy_transaction_change = False
        if executed_action is not None:
            if "individual_plan_change_observed" in executed_action:
                direct_change = (
                    executed_action.get("individual_plan_change_observed")
                    is True
                )
            else:
                applied_plan_id = str(
                    executed_action.get("applied_plan_id") or ""
                )
                legacy_transaction_change = bool(
                    applied_plan_id and applied_plan_id in changed_plan_ids
                )
        change_observed = bool(
            consumed
            and (direct_change or legacy_transaction_change or round_change)
        )
        proposal_source = (
            executed_action
            or schema_action
            or parameter_row
            or rejected_parameter
            or rejected_action
            or schema_rejected_action
            or {}
        )
        proposal_target_plan_id = _proposal_execution_target_plan_id(
            proposal_source
        )
        mutated_candidate_plan_id = (
            _mutated_candidate_plan_id(
                executed_action,
                changed_rows,
                proposal_target_plan_id=proposal_target_plan_id,
            )
            if kind == "structural_action" and direct_change
            else None
        )
        candidate_action_applied = bool(consumed)
        if kind == "parameter_directive":
            # A consumed parameter patch applies to the regenerated candidate
            # set as a whole.  Its individual quality effect is still joint,
            # but the adopted winner necessarily passed through that patch.
            final_plan_adopted = bool(consumed and adopted)
        else:
            # A candidate-bound structural action enters the final plan only
            # when the exact mutated candidate wins the round.  Round adoption
            # alone is not sufficient evidence.
            final_plan_adopted = bool(
                candidate_action_applied
                and adopted
                and mutated_candidate_plan_id
                and str(mutated_candidate_plan_id)
                == str(adopted_plan_id or "")
            )
        rejected_row = (
            rejected_parameter
            or rejected_action
            or schema_rejected_action
        )
        if direct_change:
            attribution = "direct_sequential_structural_change"
        elif legacy_transaction_change:
            attribution = "legacy_joint_transaction_change"
        elif change_observed:
            attribution = "joint_round_change"
        else:
            attribution = "no_observed_change"
        rows.append(
            {
                "proposal_id": proposal_id,
                "proposal_kind": kind,
                "round": round_number,
                "proposed": True,
                "regeneration_completed": bool(regenerated),
                "schema_accepted": bool(
                    parameter_row is not None or schema_action is not None
                ),
                "accepted": accepted,
                "consumed": consumed,
                "changed": change_observed,
                "change_observed": change_observed,
                "change_attribution": attribution,
                "individual_causal_effect_proven": False,
                "individual_plan_change_proven": bool(direct_change),
                "individual_quality_gain_proven": False,
                "causal_claim_scope": (
                    "direct_sequential_plan_mutation_no_quality_attribution"
                    if direct_change
                    else "joint_round_association"
                    if change_observed
                    else "none"
                ),
                # Compatibility alias: ``adopted`` now means adoption into the
                # final plan, not merely that some candidate action ran in an
                # adopted round.
                "adopted": final_plan_adopted,
                "candidate_action_applied": candidate_action_applied,
                "final_plan_adopted": final_plan_adopted,
                "round_adopted": bool(adopted),
                "rejected_reason": (
                    rejected_row.get("rejected_reason")
                    if isinstance(rejected_row, dict)
                    else None
                ),
                **_proposal_origin_fields(proposal_source),
                "consumed_by": (
                    parameter_row.get("consumed_by", [])
                    if isinstance(parameter_row, dict)
                    else ["OptimizationActionExecutor"]
                    if executed_action is not None
                    else []
                ),
                "round_proposed_winner_id": round_winner_id,
                "proposal_target_plan_id": proposal_target_plan_id,
                "mutated_candidate_plan_id": mutated_candidate_plan_id,
                "executor_applied_plan_id": (
                    executed_action.get("applied_plan_id")
                    if isinstance(executed_action, dict)
                    else None
                ),
                # The legacy field remains readable, but is proposal-specific
                # and can no longer silently carry the round winner.
                "proposed_plan_id": (
                    mutated_candidate_plan_id or proposal_target_plan_id
                ),
                "proposed_plan_id_semantics": (
                    "mutated_candidate_or_proposal_target"
                ),
                "adopted_plan_id": adopted_plan_id,
                "changed_candidate_ids": [
                    item.get("regenerated_plan_id") for item in changed_rows
                ] if consumed else [],
                "causal_status": _round_proposal_status(
                    accepted=accepted,
                    consumed=consumed,
                    changed=change_observed,
                    adopted=final_plan_adopted,
                ),
            }
        )
    return rows


def _proposal_execution_target_plan_id(row: dict[str, Any]) -> Any:
    """Return the most authoritative candidate target recorded for a proposal."""

    evidence = row.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    return (
        row.get("applied_plan_id")
        or row.get("execution_target_plan_id")
        or evidence.get("execution_target_plan_id")
        or row.get("target_plan_id")
        or evidence.get("selected_plan_id")
        or row.get("source_target_plan_id")
        or evidence.get("source_target_plan_id")
    )


def _mutated_candidate_plan_id(
    executed_action: dict[str, Any] | None,
    changed_rows: list[dict[str, Any]],
    *,
    proposal_target_plan_id: Any,
) -> Any:
    """Resolve one action to the exact regenerated candidate it mutated.

    The executor records the pre-regeneration candidate in ``applied_plan_id``;
    candidate summaries record both that parent and the versioned result.  A
    missing or ambiguous match fails closed instead of borrowing the round
    winner.
    """

    if not isinstance(executed_action, dict):
        return None
    target = str(
        executed_action.get("applied_plan_id")
        or proposal_target_plan_id
        or ""
    )
    if not target:
        return None
    matches: list[str] = []
    for item in changed_rows:
        if not isinstance(item, dict):
            continue
        lineage_ids = {
            str(item.get("before_plan_id") or ""),
            str(item.get("parent_plan_id") or ""),
            str(item.get("base_plan_id") or ""),
            str(item.get("candidate_lineage_id") or ""),
        }
        regenerated_id = str(item.get("regenerated_plan_id") or "")
        if target in lineage_ids and regenerated_id and regenerated_id not in matches:
            matches.append(regenerated_id)
    return matches[0] if len(matches) == 1 else None


def _proposal_rows(values: Any) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not isinstance(values, list):
        return rows
    for raw in values:
        if not isinstance(raw, dict):
            continue
        item = _with_proposal_identity(raw)
        proposal_id = str(item.get("proposal_id") or "")
        if proposal_id:
            rows[proposal_id] = item
    return rows


def _parameter_consumed_by_executed_stage(
    row: dict[str, Any], generated_result: dict[str, Any]
) -> bool:
    canonical = str(row.get("canonical_parameter") or "")
    target = str(row.get("target") or canonical.split(".", 1)[0])
    target_stage = {
        "mrta": "MRTA",
        "mapf": "MAPF",
        "traffic": "TRAFFIC",
        "charging": "CHARGING",
        "game_scoring": "SCORING",
    }.get(target)
    summary = (
        generated_result.get("summary", {})
        if isinstance(generated_result, dict)
        else {}
    )
    executed_stages = (
        summary.get("executed_stages", [])
        if isinstance(summary, dict)
        else []
    )
    if target_stage and isinstance(executed_stages, list) and executed_stages:
        return target_stage in {str(item) for item in executed_stages}
    tool_name = {
        "mrta": "task_allocator_tool",
        "mapf": "path_planner_tool",
        "traffic": "traffic_analysis_tool",
        "charging": "charging_scheduler_tool",
        "game_scoring": "game_scoring_tool",
    }.get(target)
    if tool_name:
        steps = generated_result.get("steps", [])
        if isinstance(steps, list) and any(
            isinstance(item, dict)
            and item.get("tool_name") == tool_name
            and item.get("success") is True
            for item in steps
        ):
            return True
    # Some deterministic test doubles and legacy full-chain adapters expose
    # only the final success flag.  A successful full result is still evidence
    # that its accepted profile reached the scheduling chain.
    return bool(generated_result.get("success") is True and not executed_stages)


def _accepted_guidance_was_consumed(
    profile: dict[str, Any], generated_result: dict[str, Any]
) -> bool:
    parameter_consumed = any(
        isinstance(item, dict)
        and _parameter_consumed_by_executed_stage(item, generated_result)
        for item in profile.get("accepted_parameter_directives", [])
    )
    report = generated_result.get("structural_action_report", {})
    structural_consumed = bool(
        isinstance(report, dict)
        and isinstance(report.get("accepted"), list)
        and report.get("accepted")
    )
    return bool(parameter_consumed or structural_consumed)


def _candidate_summary_changed(item: dict[str, Any]) -> bool:
    return bool(
        item.get("assignment_changed")
        or item.get("plan_content_changed")
        or item.get("metric_deltas")
        or (
            item.get("score_delta") is not None
            and abs(_num(item.get("score_delta"))) > 1e-9
        )
        or item.get("before_hard_feasible") != item.get("after_hard_feasible")
        or item.get("before_hard_violation_count")
        != item.get("after_hard_violation_count")
    )


def _round_proposal_status(
    *, accepted: bool, consumed: bool, changed: bool, adopted: bool
) -> str:
    if not accepted:
        return "rejected_by_validator"
    if not consumed:
        return "accepted_not_consumed"
    if changed and adopted:
        return "adopted_with_observed_change"
    if changed:
        return "observed_change_not_adopted"
    if adopted:
        return "adopted_no_individual_change_attribution"
    return "consumed_no_observed_change"


def _candidate_assignment_fingerprint(plan: dict[str, Any] | None) -> str | None:
    if not isinstance(plan, dict):
        return None
    metrics = plan.get("metrics") if isinstance(plan.get("metrics"), dict) else {}
    recorded = metrics.get("assignment_fingerprint")
    if recorded:
        return str(recorded)
    signature = sorted(
        (
            str(item.get("task_id") or ""),
            str(item.get("robot_id") or ""),
        )
        for item in plan.get("assignments", [])
        if isinstance(item, dict)
    )
    if not signature:
        return None
    return hashlib.sha256(
        json.dumps(signature, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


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
    *,
    candidate_plans: list[dict[str, Any]] | None = None,
    current_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    advice, role_ablation_rejections = _filter_advice_guidance_for_treatment(
        advice,
        treatment,
    )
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
    if treatment is not None:
        # A formal treatment starts from one frozen parameter baseline.  The
        # legacy QualityGate heuristics above remain available to production
        # compatibility runs, but are not an unregistered experimental
        # intervention.
        max_tasks = 1
        low_battery_threshold = 30.0
        deep_evaluation_top_k = 5
        translated = [
            item
            for item in translated
            if item.get("parameter")
            not in {
                "mrta.max_tasks_per_robot",
                "mrta.low_battery_threshold",
                "deep_evaluation_top_k",
            }
        ]
    else:
        deep_evaluation_top_k = min(max_top_k, 5 + round_number * 5)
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
    applicability_context = {
        "candidate_plans": [
            item for item in (candidate_plans or []) if isinstance(item, dict)
        ],
        "current_plan": current_plan if isinstance(current_plan, dict) else None,
        "current_plan_id": (
            current_plan.get("plan_id") if isinstance(current_plan, dict) else None
        ),
        "target_plan_id": (
            current_plan.get("plan_id")
            if isinstance(current_plan, dict)
            else advice.get("target_plan_id")
        ),
        "llm_requested_target_plan_id": advice.get(
            "llm_requested_target_plan_id"
        ),
        "observed_metrics": observed,
    }
    contextual_validator = ContextualParameterValidator()
    typed_directives: list[OptimizationDirective] = []
    schema_directive_rejections: list[dict[str, Any]] = []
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
    execution_disabled_rejections = (
        [
            {
                **item,
                "rejected_reason": "directive_execution_disabled_by_treatment",
                "applicability_reason": "experiment_treatment_isolation",
            }
            for item in advice.get("optimization_directives", [])
            if isinstance(item, dict)
        ]
        if parameter_validator_enabled and not directive_execution_enabled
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
        except (TypeError, ValueError) as exc:
            schema_directive_rejections.append(
                {
                    **item,
                    "rejected_reason": f"schema_invalid:{exc}",
                }
            )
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
                proposal_id=adjustment.get("proposal_id"),
                agent=str(adjustment.get("source_agent") or "LLMOptimizationAdvisor"),
                target="game_scoring",
                parameter=weight_key,
                operation="increase",
                value=_clip(_num(adjustment.get("delta")), 0.0, 0.20),
                reason=str(adjustment.get("reason") or "Increase weak-objective utility weight."),
                evidence={
                    **(
                        adjustment.get("evidence", {})
                        if isinstance(adjustment.get("evidence"), dict)
                        else {}
                    ),
                    "objective": adjustment.get("objective"),
                },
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
    typed_preview = contextual_validator.apply(
        ParameterValidator().apply(typed_directives, parameter_values),
        parameter_values,
        applicability_context,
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
                    proposal_id=legacy.get("proposal_id"),
                    agent=str(legacy.get("source_agent") or "LLMOptimizationAdvisor"),
                    target=target,
                    parameter=parameter,
                    operation=operation,
                    value=value,
                    reason=str(legacy.get("reason") or legacy.get("action")),
                    evidence={
                        **(
                            legacy.get("evidence", {})
                            if isinstance(legacy.get("evidence"), dict)
                            else {}
                        ),
                        "legacy_action": legacy.get("action"),
                    },
                    confidence=0.7,
                    expected_effect=str(legacy.get("expected_effect") or "Improve regenerated plan quality."),
                )
            )
    patch_result = contextual_validator.apply(
        ParameterValidator().apply(typed_directives, parameter_values),
        parameter_values,
        applicability_context,
    )
    patch_result["rejected"].extend(
        contextual_validator.annotate_rejection(item, applicability_context)
        for item in frozen_weight_rejections
    )
    patch_result["rejected"].extend(
        contextual_validator.annotate_rejection(item, applicability_context)
        for item in validator_disabled_rejections
    )
    patch_result["rejected"].extend(
        contextual_validator.annotate_rejection(item, applicability_context)
        for item in execution_disabled_rejections
    )
    patch_result["rejected"].extend(
        contextual_validator.annotate_rejection(item, applicability_context)
        for item in schema_directive_rejections
    )
    patch_result["rejected"].extend(
        contextual_validator.annotate_rejection(item, applicability_context)
        for item in role_ablation_rejections["optimization_directives"]
    )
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
    rejected_actions.extend(
        role_ablation_rejections["optimization_actions"]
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
        "enforce_global_task_capacity": False,
        "deep_evaluation_top_k": deep_evaluation_top_k,
        "planner_name": "prioritized_mapf",
        "mapf_max_time": int(patched["mapf.max_time"]),
        "traffic_parameters": {
            "critical_conflict_threshold": int(patched["traffic.critical_conflict_threshold"]),
            "manual_review_severity_threshold": float(patched["traffic.manual_review_severity_threshold"]),
        },
        "charging_parameters": {
            **(
                dict(treatment.baseline_charging_parameters)
                if treatment is not None
                else {}
            ),
            "low_battery_threshold": float(patched["charging.low_battery_threshold"]),
            "safe_battery_threshold": float(patched["charging.safe_battery_threshold"]),
            "reserve_battery": float(patched["charging.reserve_battery"]),
        },
        "movement_energy_rate_per_edge": (
            float(treatment.movement_energy_rate_per_edge)
            if treatment is not None
            else 0.2
        ),
        "scoring_weights": weights,
        "evaluation_weights_frozen": freeze_evaluation_weights,
        "formal_parameter_baseline_policy": (
            "fixed_no_implicit_quality_gate_patch"
            if treatment is not None
            else "legacy_adaptive_quality_gate_policy"
        ),
        "evaluate_all_candidates": bool(
            treatment is not None and treatment.evaluate_all_candidates
        ),
        "strict_solver": bool(treatment is not None and treatment.strict_solver),
        "enable_ortools": bool(treatment is not None),
        "structural_actions": [
            _with_proposal_identity(item.model_dump(mode="json"))
            for item in parsed_actions
        ],
        "rejected_structural_actions": [
            _with_proposal_identity(item)
            for item in rejected_actions
            if isinstance(item, dict)
        ],
        "experiment_treatment": (
            treatment.model_dump(mode="json") if treatment is not None else None
        ),
        "translated_parameters": [*translated, *patch_result["accepted"]],
        "accepted_parameter_directives": [
            _with_proposal_identity(item)
            for item in patch_result["accepted"]
            if isinstance(item, dict)
        ],
        "rejected_parameter_directives": [
            _with_proposal_identity(item)
            for item in patch_result["rejected"]
            if isinstance(item, dict)
        ],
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
        "proposal_id": objective.get("proposal_id"),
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
        "proposal_id": directive.get("proposal_id"),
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
            filtered.append(
                _filter_nested_guidance_for_treatment(
                    opinion,
                    treatment,
                    enabled,
                    agent_roles,
                )
            )
    return filtered


def _filter_advice_guidance_for_treatment(
    advice: dict[str, Any],
    treatment: ExperimentTreatment | None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Fail closed for undeclared or ablated experimental guidance.

    Preregistered treatments accept only the typed
    ``optimization_directives``/``optimization_actions`` contract.  Historical
    Advisor ``directives`` and ``score_adjustments`` are presentation and
    backwards-compatibility fields; silently translating them into parameters
    would create a second, unregistered execution path.
    """

    copied = deepcopy(advice)
    rejected: dict[str, list[dict[str, Any]]] = {
        "optimization_directives": [],
        "optimization_actions": [],
    }
    if treatment is not None:
        for collection in ("directives", "score_adjustments"):
            values = copied.get(collection, [])
            proposal_format = (
                "legacy_directive"
                if collection == "directives"
                else "legacy_score_adjustment"
            )
            if not isinstance(values, list):
                rejected["optimization_directives"].append(
                    {
                        "proposal_format": proposal_format,
                        "rejected_reason": "proposal_collection_not_list",
                    }
                )
                copied[collection] = []
                continue
            rejected["optimization_directives"].extend(
                {
                    **deepcopy(item),
                    "proposal_format": proposal_format,
                    "rejected_reason": (
                        "legacy_advisor_translation_disabled_by_"
                        "experiment_treatment"
                    ),
                    "applicability_reason": "preregistered_typed_contract",
                }
                for item in values
                if isinstance(item, dict)
            )
            copied[collection] = []
        copied["formal_legacy_advisor_translation"] = (
            "disabled_by_experiment_treatment"
        )
    if (
        treatment is None
        or not treatment.strict_role_ablation
        or not treatment.directive_execution_enabled
    ):
        return copied, rejected
    enabled = set(treatment.enabled_agent_roles)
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
    advisor_names = {"LLMOptimizationAdvisor", "OptimizationAdvisor"}
    for collection in rejected:
        raw_values = copied.get(collection, [])
        if not isinstance(raw_values, list):
            copied[collection] = []
            rejected[collection].append(
                {"rejected_reason": "proposal_collection_not_list"}
            )
            continue
        accepted: list[dict[str, Any]] = []
        for raw in raw_values:
            if not isinstance(raw, dict):
                rejected[collection].append(
                    {"rejected_reason": "proposal_not_mapping"}
                )
                continue
            agent = str(raw.get("agent") or "")
            role = agent_roles.get(agent)
            allowed = bool(role and role in enabled)
            if agent in advisor_names:
                allowed = bool(treatment.optimization_advisor_enabled)
            domain_role = _proposal_domain_role(raw)
            dispatcher_generalist = bool(
                treatment.treatment_id == "M1"
                and agent == "DispatcherAgent"
            )
            if (
                allowed
                and domain_role
                and domain_role not in enabled
                and not dispatcher_generalist
            ):
                allowed = False
                domain_rejection = True
            else:
                domain_rejection = False
            if allowed:
                accepted.append(deepcopy(raw))
            else:
                rejected[collection].append(
                    {
                        **deepcopy(raw),
                        "rejected_reason": (
                            "professional_domain_disabled_by_experiment_treatment"
                            if domain_rejection
                            else
                            "source_role_disabled_by_experiment_treatment"
                            if role
                            else "proposal_source_role_unknown"
                        ),
                        "professional_domain_role": domain_role,
                        "applicability_reason": (
                            "strict_role_ablation"
                        ),
                    }
                )
        copied[collection] = accepted
    legacy_values = copied.get("directives", [])
    if not isinstance(legacy_values, list):
        copied["directives"] = []
        rejected["optimization_directives"].append(
            {
                "rejected_reason": "proposal_collection_not_list",
                "proposal_format": "legacy_directive",
            }
        )
    else:
        accepted_legacy: list[dict[str, Any]] = []
        for raw in legacy_values:
            if not isinstance(raw, dict):
                rejected["optimization_directives"].append(
                    {
                        "rejected_reason": "proposal_not_mapping",
                        "proposal_format": "legacy_directive",
                    }
                )
                continue
            agent = str(
                raw.get("source_agent")
                or raw.get("agent")
                or "LLMOptimizationAdvisor"
            )
            role = agent_roles.get(agent)
            allowed = bool(role and role in enabled)
            if agent in advisor_names:
                allowed = bool(treatment.optimization_advisor_enabled)
            domain_role = _proposal_domain_role(raw)
            dispatcher_generalist = bool(
                treatment.treatment_id == "M1"
                and agent == "DispatcherAgent"
            )
            domain_rejection = bool(
                allowed
                and domain_role
                and domain_role not in enabled
                and not dispatcher_generalist
            )
            if allowed and not domain_rejection:
                accepted_legacy.append(deepcopy(raw))
                continue
            rejected["optimization_directives"].append(
                {
                    **deepcopy(raw),
                    "source_agent": agent,
                    "proposal_format": "legacy_directive",
                    "rejected_reason": (
                        "professional_domain_disabled_by_experiment_treatment"
                        if domain_rejection
                        else
                        "source_role_disabled_by_experiment_treatment"
                        if role
                        else "proposal_source_role_unknown"
                    ),
                    "professional_domain_role": domain_role,
                    "applicability_reason": "strict_role_ablation",
                }
            )
        copied["directives"] = accepted_legacy
    return copied, rejected


def _filter_nested_guidance_for_treatment(
    opinion: dict[str, Any],
    treatment: ExperimentTreatment,
    enabled_roles: set[str],
    agent_roles: dict[str, str],
) -> dict[str, Any]:
    """Prevent Judge or other enabled envelopes from restoring ablated roles."""

    copied = deepcopy(opinion)
    metadata = copied.get("metadata")
    if not isinstance(metadata, dict):
        return copied
    rejected: list[dict[str, Any]] = []
    for collection in ("optimization_directives", "optimization_actions"):
        raw_values = metadata.get(collection, [])
        if not isinstance(raw_values, list):
            metadata[collection] = []
            rejected.append(
                {"proposal_kind": collection, "reason": "proposal_collection_not_list"}
            )
            continue
        accepted: list[dict[str, Any]] = []
        for index, proposal in enumerate(raw_values):
            if not isinstance(proposal, dict):
                rejected.append(
                    {
                        "proposal_kind": collection,
                        "proposal_index": index,
                        "reason": "proposal_not_mapping",
                    }
                )
                continue
            source_agent = str(proposal.get("agent") or "")
            source_role = agent_roles.get(source_agent, "")
            domain_role = _proposal_domain_role(proposal)
            evidence = proposal.get("evidence")
            evidence = evidence if isinstance(evidence, dict) else {}
            provenance = proposal.get("debate_provenance")
            if not isinstance(provenance, dict):
                provenance = evidence.get("debate_provenance")
            if not isinstance(provenance, dict):
                provenance = proposal.get("execution_provenance")
            if not isinstance(provenance, dict):
                provenance = evidence.get("execution_provenance")
            reason = ""
            if not source_agent or not source_role:
                reason = "proposal_source_role_unknown"
            elif source_role not in enabled_roles:
                reason = "source_role_disabled_by_experiment_treatment"
            elif (
                domain_role
                and domain_role not in enabled_roles
                and not (
                    treatment.treatment_id == "M1"
                    and str(copied.get("agent_name") or "")
                    == "DispatcherAgent"
                )
            ):
                reason = (
                    "professional_domain_disabled_by_experiment_treatment"
                )
            elif isinstance(provenance, dict):
                provenance_agent = str(
                    provenance.get("source_agent_name") or ""
                )
                provenance_role = str(
                    provenance.get("source_agent_role") or ""
                )
                # Judge execution guidance is authored by the Judge while the
                # action.agent can identify the specialist objective.  For all
                # other envelopes, provenance and proposal author must agree.
                is_judge_execution = (
                    provenance.get("materialization_stage")
                    == "post_judge_execution_binding"
                )
                if (
                    not is_judge_execution
                    and provenance_agent
                    and provenance_agent != source_agent
                ):
                    reason = "proposal_agent_source_mismatch"
                elif (
                    provenance_role
                    and provenance_role not in enabled_roles
                ):
                    reason = "provenance_role_disabled_by_experiment_treatment"
            if reason:
                rejected.append(
                    {
                        "proposal_kind": collection,
                        "proposal_index": index,
                        "source_agent_name": source_agent or None,
                        "source_agent_role": source_role or None,
                        "professional_domain_role": domain_role,
                        "reason": reason,
                    }
                )
                continue
            accepted.append(deepcopy(proposal))
        metadata[collection] = accepted
    metadata["nested_guidance_execution_filter"] = {
        "enabled_agent_roles": sorted(enabled_roles),
        "rejected_proposals": rejected,
    }
    return copied


def _proposal_domain_role(proposal: dict[str, Any]) -> str | None:
    """Map an executable patch to the specialist capability it mutates."""

    action_type = str(proposal.get("action_type") or "").upper()
    action_domains = {
        "SWAP_TASK_ORDER": "order_priority",
        "REASSIGN_TASK": "robot_resource",
        "INSERT_CHARGE": "charging_resource",
        "SET_MAPF_PRIORITY": "traffic_safety",
    }
    if action_type:
        return action_domains.get(action_type)
    legacy_action = str(proposal.get("action") or "")
    legacy_domains = {
        "increase_traffic_safety_weight": "traffic_safety",
        "penalize_low_battery_long_distance_assignment": (
            "charging_resource"
        ),
        "increase_order_fulfillment_capacity": "order_priority",
        "rebalance_global_robot_workload": "robot_resource",
        "increase_rule_compliance_weight": "rule_rag",
    }
    if legacy_action:
        return legacy_domains.get(legacy_action)
    target = str(proposal.get("target") or "").lower()
    parameter = str(proposal.get("parameter") or "").lower()
    if target in {"traffic", "mapf"}:
        return "traffic_safety"
    if target == "charging":
        return "charging_resource"
    if target in {"rule", "rule_rag"}:
        return "rule_rag"
    if target == "mrta":
        if "battery" in parameter or "charging" in parameter:
            return "charging_resource"
        if "max_tasks" in parameter or "deadline" in parameter:
            return "order_priority"
        return "robot_resource"
    if target == "game_scoring":
        if "traffic" in parameter:
            return "traffic_safety"
        if "energy" in parameter or "charging" in parameter:
            return "charging_resource"
        if "rule" in parameter:
            return "rule_rag"
        if "deadline" in parameter or "fulfillment" in parameter:
            return "order_priority"
        if "load" in parameter:
            return "robot_resource"
    return None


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
            domain_role = _proposal_domain_role(proposal)
            dispatcher_generalist = bool(
                treatment.treatment_id == "M1"
                and source_agent == "DispatcherAgent"
            )
            reason = ""
            if not source_agent or not source_role:
                reason = "incomplete_debate_provenance"
            elif canonical_role and canonical_role != source_role:
                reason = "source_agent_role_mismatch"
            elif str(proposal.get("agent") or "") != source_agent:
                reason = "proposal_agent_source_mismatch"
            elif source_role not in enabled_roles:
                reason = "source_role_disabled_by_experiment_treatment"
            elif (
                domain_role
                and domain_role not in enabled_roles
                and not dispatcher_generalist
            ):
                reason = (
                    "professional_domain_disabled_by_experiment_treatment"
                )
            if reason:
                row = {
                    "proposal_kind": proposal_kind,
                    "proposal_index": index,
                    "source_agent_name": source_agent or None,
                    "source_agent_role": source_role or None,
                    "source_opinion_id": provenance.get("source_opinion_id"),
                    "reason": reason,
                }
                if reason.startswith("professional_domain_"):
                    row["professional_domain_role"] = domain_role
                rejected.append(row)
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
