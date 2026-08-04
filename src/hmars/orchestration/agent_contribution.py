"""Measured Agent contribution report derived from accepted plan changes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


AGENT_METRICS = {
    "OrderPriorityAgent": ("deadline", ("game_deadline_satisfaction_score", "deadline_satisfaction_score"), "increase"),
    "RobotResourceAgent": ("load_balance", ("game_load_balance_score", "load_balance_score"), "increase"),
    "TrafficSafetyAgent": ("traffic_conflicts", ("traffic_conflict_count",), "decrease"),
    "ChargingResourceAgent": ("energy_risk", ("energy_risk_score",), "decrease"),
    "RuleRAGAgent": ("rule_compliance", ("game_rule_compliance_score", "rule_compliance_score"), "increase"),
}

_POST_JUDGE_BUILDER_STAGE = "post_judge_candidate_bound_action_builder"
_POST_JUDGE_BUILDER_ORIGIN = "post_judge_candidate_bound_builder"
_POST_JUDGE_BUILDER_AUTHORSHIP = (
    "deterministic_materialization_from_agent_evaluation"
)


def build_agent_contribution_report(
    baseline: dict[str, Any], final_plan: dict[str, Any], trace: dict[str, Any], opinions: list[dict[str, Any]], judge: dict[str, Any],
) -> dict[str, Any]:
    before = baseline.get("metrics", {}) if isinstance(baseline.get("metrics"), dict) else {}
    after = final_plan.get("metrics", {}) if isinstance(final_plan.get("metrics"), dict) else {}
    accepted_proposals = _accepted_proposals(trace, opinions)
    accepted_by_agent: dict[str, list[dict[str, Any]]] = {}
    structural_by_agent: dict[str, list[dict[str, Any]]] = {}
    for proposal in accepted_proposals:
        destination = (
            accepted_by_agent
            if proposal["proposal_kind"] == "parameter_directive"
            else structural_by_agent
        )
        destination.setdefault(str(proposal["agent"]), []).append(proposal)
    rows = []
    for agent, (objective, keys, direction) in AGENT_METRICS.items():
        before_value = _first(before, keys)
        after_value = _first(after, keys)
        raw_change = after_value - before_value
        improvement = raw_change if direction == "increase" else -raw_change
        percent = (improvement / abs(before_value) * 100) if abs(before_value) > 1e-9 else (100.0 if improvement > 0 else 0.0)
        directives = accepted_by_agent.get(agent, [])
        structural_actions = structural_by_agent.get(agent, [])
        proposals = [*directives, *structural_actions]
        consumed_proposals = [
            item for item in proposals if item.get("consumed") is True
        ]
        has_deterministic_builder_action = any(
            _is_post_judge_builder(item)
            for item in structural_actions
            if item.get("consumed") is True
        )
        verification_status = _verification_status(
            directives=directives,
            structural_actions=structural_actions,
            improvement=improvement,
        )
        # An adopted directive and a better end-of-round metric establish only
        # association.  ``effective`` is intentionally reserved for a direct
        # effect backed by isolated counterfactual evidence; otherwise the
        # measured gain belongs to the adopted round as a joint outcome.
        effective = verification_status == "direct_verified"
        joint_effective = verification_status == "joint_verified"
        rows.append({
            "agent_name": agent, "objective": objective,
            "before": round(before_value, 4), "after": round(after_value, 4),
            "absolute_improvement": round(improvement, 4), "improvement_percent": round(percent, 2),
            "accepted_directive_count": len(directives),
            "accepted_parameters": [
                item.get("canonical_parameter") for item in directives
            ],
            "accepted_structural_action_count": len(structural_actions),
            "accepted_proposal_count": len(proposals),
            "consumed_proposal_count": len(consumed_proposals),
            "accepted_not_consumed_proposal_count": (
                len(proposals) - len(consumed_proposals)
            ),
            "accepted_action_types": [
                item.get("action_type") for item in structural_actions
            ],
            "effective": effective,
            "joint_effective": joint_effective,
            "verification_status": verification_status,
            "proposal_origin": _aggregate_text(
                proposals, "proposal_origin"
            ),
            "proposal_origins": _unique_values(
                proposals, "proposal_origin"
            ),
            "authorship": _aggregate_text(proposals, "authorship"),
            "authorship_values": _unique_values(proposals, "authorship"),
            "llm_authored": _aggregate_optional_bool(
                proposals, "llm_authored"
            ),
            "source_agent_llm_sources": _unique_values(
                proposals, "source_agent_llm_source"
            ),
            "causal_claim_scope": _row_causal_claim_scope(
                proposals,
                improvement=improvement,
            ),
            "causal_claim_scopes": _unique_values(
                proposals, "causal_claim_scope"
            ),
            "claim": _claim(
                agent,
                objective,
                percent,
                improvement,
                bool(directives),
                verification_status=verification_status,
                deterministic_builder_action=has_deterministic_builder_action,
                accepted_structural_action=bool(structural_actions),
            ),
        })
    structural = _plan_signature(baseline) != _plan_signature(final_plan)
    selected_by_agent = {
        str(item.get("agent_name")): (item.get("metadata") or {}).get("selected_plan_id")
        for item in opinions if isinstance(item, dict) and isinstance(item.get("metadata"), dict)
    }
    evaluated_agents = sorted(
        str(item.get("agent_name"))
        for item in opinions
        if isinstance(item, dict)
        and item.get("agent_name")
        and isinstance(item.get("metadata"), dict)
        and item["metadata"].get("multi_candidate_evaluation")
    )
    accepted_directive_agents = sorted(name for name, directives in accepted_by_agent.items() if directives)
    before_score = _first(before, ("canonical_score", "game_total_score"))
    after_score = _first(after, ("canonical_score", "game_total_score"))
    consumed_proposals = [
        item for item in accepted_proposals if item.get("consumed") is True
    ]
    deterministic_builder_proposals = [
        item for item in consumed_proposals if _is_post_judge_builder(item)
    ]
    score_improved = after_score > before_score
    if structural and score_improved and deterministic_builder_proposals:
        joint_outcome = (
            "deterministic_candidate_bound_materialization_improved_"
            "validated_joint_score"
        )
        report_claim_scope = "joint_validated_outcome_only"
    elif structural and score_improved and consumed_proposals:
        joint_outcome = "multi_agent_compromise_improved_validated_score"
        report_claim_scope = "joint_round_metric_association"
    else:
        joint_outcome = (
            "multi_agent_guidance_was_evaluated_without_claiming_"
            "unmeasured_benefit"
        )
        report_claim_scope = "none"
    return {
        "created_at": utc_now_str(),
        "baseline_plan_id": baseline.get("plan_id"), "final_plan_id": final_plan.get("plan_id"),
        "plan_structurally_changed": structural,
        "assignment_changes": _assignment_change_count(baseline, final_plan),
        "task_sequence_changed": _task_sequences(baseline) != _task_sequences(final_plan),
        "charging_actions_changed": _charging_actions(baseline) != _charging_actions(final_plan),
        "judge_selected_plan_id": judge.get("selected_plan_id"),
        "judge_optimization_action_count": len(judge.get("optimization_actions", [])),
        "agent_selected_plans": selected_by_agent,
        "multi_candidate_evaluation_agents": evaluated_agents,
        "accepted_directive_agents": accepted_directive_agents,
        "accepted_directive_agent_count": len(accepted_directive_agents),
        "joint_score_before": round(before_score, 4),
        "joint_score_after": round(after_score, 4),
        "joint_score_improvement": round(after_score - before_score, 4),
        "joint_outcome": joint_outcome,
        "proposal_origin": _aggregate_text(
            accepted_proposals, "proposal_origin"
        ),
        "proposal_origins": _unique_values(
            accepted_proposals, "proposal_origin"
        ),
        "authorship": _aggregate_text(accepted_proposals, "authorship"),
        "authorship_values": _unique_values(
            accepted_proposals, "authorship"
        ),
        "llm_authored": _aggregate_optional_bool(
            accepted_proposals, "llm_authored"
        ),
        "causal_claim_scope": report_claim_scope,
        "accepted_proposals": accepted_proposals,
        "consumed_proposal_count": len(consumed_proposals),
        "accepted_not_consumed_proposal_count": (
            len(accepted_proposals) - len(consumed_proposals)
        ),
        "contributions": rows,
        "effective_agent_count": sum(bool(item["effective"]) for item in rows),
        "joint_verified_agent_count": sum(
            item["verification_status"] == "joint_verified" for item in rows
        ),
        "evidence_policy": (
            "An accepted proposal and an improved objective metric establish a "
            "joint round association, not an individually causal Agent gain. "
            "direct_verified requires a trusted isolated-counterfactual execution "
            "contract emitted by OptimizationLoop; proposal-authored flags are "
            "not evidence. Accepted proposals that were not consumed establish "
            "no contribution. "
            "Post-Judge candidate-bound builder gains are also joint validated "
            "outcomes of deterministic materialization from Agent evaluation, "
            "not LLM-authored or individually causal Agent gains."
        ),
    }


def save_agent_contribution_report(report: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    target = resolve_output_path(output_dir); target.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    path = target / f"agent_contribution_report_{timestamp}.json"
    path.write_text(json.dumps(to_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def _claim(
    agent: str,
    objective: str,
    percent: float,
    improvement: float,
    accepted: bool,
    *,
    verification_status: str | None = None,
    deterministic_builder_action: bool = False,
    accepted_structural_action: bool = False,
) -> str:
    if verification_status == "causal_evidence_missing":
        return (
            f"A proposal associated with {agent} lacks a stable proposal ID or "
            "matching OptimizationLoop causal row; its consumption is unknown "
            f"and no contribution to the measured {objective} change is claimed."
        )
    if verification_status == "accepted_not_consumed":
        return (
            f"A proposal associated with {agent} passed acceptance checks but was "
            "not consumed by an executed optimization stage; no contribution to "
            f"the measured {objective} change is claimed."
        )
    if deterministic_builder_action and improvement > 0:
        return (
            f"A deterministic post-Judge action materialized from {agent}'s "
            f"candidate evaluation was accepted and the joint {objective} metric "
            f"improved by {percent:.2f}%. This is not an LLM-authored action or "
            "evidence of an individually causal Agent gain."
        )
    if deterministic_builder_action:
        return (
            f"A deterministic post-Judge action materialized from {agent}'s "
            f"candidate evaluation was accepted, but measured {objective} did not "
            "improve; no positive Agent or LLM contribution is claimed."
        )
    if accepted and improvement > 0:
        if verification_status == "direct_verified":
            return (
                f"Isolated counterfactual evidence verified that {agent}'s "
                f"accepted parameter directive improved {objective} by "
                f"{percent:.2f}%."
            )
        return (
            f"A parameter directive associated with {agent} was accepted and the "
            f"joint round {objective} metric improved by {percent:.2f}%. Without "
            "isolated counterfactual evidence, no individually causal Agent gain "
            "is claimed."
        )
    if accepted: return f"{agent} changed algorithm parameters, but measured {objective} did not improve; no positive contribution is claimed."
    if accepted_structural_action:
        return (
            f"A structural action associated with {agent} was accepted, but no "
            f"individually attributable improvement in {objective} is claimed."
        )
    return f"{agent} was evaluated, but no directive was accepted in the final adopted plan."


def _accepted_proposals(
    trace: dict[str, Any], opinions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return adopted executable proposals with conservative provenance.

    Structural actions are read from the executor report when it is available;
    schema acceptance alone does not prove that an action was applied.  Legacy
    traces without an executor report retain their previous interpretation.
    """

    opinion_sources = _opinion_llm_sources(opinions)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    for round_item in rounds if isinstance(rounds, list) else []:
        if not isinstance(round_item, dict) or not round_item.get("adopted"):
            continue
        round_number = int(
            round_item.get("round", round_item.get("optimization_round", 0)) or 0
        )
        causal_by_id = {
            str(item.get("proposal_id")): item
            for item in round_item.get("proposal_causality", [])
            if isinstance(item, dict) and item.get("proposal_id")
        }
        for directive in round_item.get("accepted_parameter_directives", []):
            if not isinstance(directive, dict):
                continue
            record = _proposal_record(
                directive,
                proposal_kind="parameter_directive",
                round_number=round_number,
                opinion_sources=opinion_sources,
                causal_by_id=causal_by_id,
            )
            _append_unique_proposal(rows, seen, record)

        report = round_item.get("structural_action_report")
        report_present = isinstance(report, dict) and isinstance(
            report.get("accepted"), list
        )
        structural_values = (
            report.get("accepted", [])
            if report_present
            else round_item.get("accepted_structural_actions", [])
        )
        for action in structural_values:
            if not isinstance(action, dict):
                continue
            record = _proposal_record(
                action,
                proposal_kind="structural_action",
                round_number=round_number,
                opinion_sources=opinion_sources,
                causal_by_id=causal_by_id,
            )
            _append_unique_proposal(rows, seen, record)
    return rows


def _proposal_record(
    proposal: dict[str, Any],
    *,
    proposal_kind: str,
    round_number: int,
    opinion_sources: dict[str, str],
    causal_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    agent = str(proposal.get("agent") or "unknown")
    evidence = (
        proposal.get("evidence")
        if isinstance(proposal.get("evidence"), dict)
        else {}
    )
    debate_provenance = (
        evidence.get("debate_provenance")
        if isinstance(evidence.get("debate_provenance"), dict)
        else {}
    )
    proposal_id = str(
        proposal.get("proposal_id") or evidence.get("proposal_id") or ""
    )
    causal = causal_by_id.get(proposal_id, {}) if proposal_id else {}
    causal_evidence_status = (
        "matched"
        if proposal_id and causal
        else "missing_proposal_id"
        if not proposal_id
        else "missing_causal_row"
    )
    materialization_stage = str(
        debate_provenance.get("materialization_stage")
        or evidence.get("materialization_stage")
        or proposal.get("materialization_stage")
        or ""
    )
    origin = str(
        proposal.get("proposal_origin")
        or evidence.get("proposal_origin")
        or debate_provenance.get("proposal_origin")
        or ""
    )
    is_builder = _builder_marker(origin, materialization_stage)
    if not origin:
        origin = (
            _POST_JUDGE_BUILDER_ORIGIN
            if is_builder
            else "agent_parameter_directive"
            if proposal_kind == "parameter_directive"
            else "legacy_agent_structural_action"
        )
    authorship = str(
        proposal.get("authorship")
        or evidence.get("authorship")
        or debate_provenance.get("authorship")
        or (
            _POST_JUDGE_BUILDER_AUTHORSHIP
            if is_builder
            else "agent_guidance_origin_not_explicitly_recorded"
        )
    )
    explicit_llm_authored = _first_optional_bool(
        proposal.get("llm_authored"),
        evidence.get("llm_authored"),
        debate_provenance.get("llm_authored"),
    )
    llm_authored = False if is_builder else explicit_llm_authored
    source_agent_llm_source = str(
        proposal.get("source_agent_llm_source")
        or evidence.get("source_agent_llm_source")
        or debate_provenance.get("source_agent_llm_source")
        or opinion_sources.get(agent)
        or "unknown"
    )
    # Causal scope is an execution fact.  Agent-authored proposal/evidence
    # fields may describe an intended claim but cannot establish one.
    causal_scope = str(causal.get("causal_claim_scope") or "")
    if is_builder:
        # Even when the executor proves a direct plan mutation, the subsequent
        # quality delta belongs to the validated round as a whole.  The Agent
        # supplied evaluation evidence; the deterministic builder authored the
        # concrete action.
        causal_scope = "joint_validated_outcome_only"
    elif not causal_scope:
        causal_scope = (
            "joint_round_metric_association"
            if proposal_kind == "parameter_directive"
            else "accepted_structural_action_without_isolated_quality_effect"
        )
    # Proposal/evidence fields are authored upstream by Agents and therefore
    # cannot prove their own causal effect.  The current OptimizationLoop emits
    # no isolated-counterfactual execution artifact, so these claims fail
    # closed.  A future direct attribution path must consume and validate an
    # OptimizationLoop-owned artifact/trace contract here.
    isolated_counterfactual_verified = False
    # Acceptance-list membership is not execution evidence.  Missing proposal
    # identity or a missing causal row must fail closed instead of inheriting
    # the historical implicit-consumed default.
    consumed = bool(
        causal_evidence_status == "matched" and causal.get("consumed") is True
    )
    return {
        "proposal_id": proposal_id or None,
        "proposal_kind": proposal_kind,
        "agent": agent,
        "round": round_number,
        "proposal_origin": origin,
        "authorship": authorship,
        "llm_authored": llm_authored,
        "source_agent_llm_source": source_agent_llm_source,
        "causal_claim_scope": causal_scope,
        "isolated_counterfactual_verified": (
            isolated_counterfactual_verified
        ),
        "isolated_counterfactual_evidence": None,
        "accepted": causal.get("accepted", True),
        "consumed": consumed,
        "consumption_status": (
            "consumed"
            if consumed
            else "not_consumed"
            if causal_evidence_status == "matched"
            else "unknown"
        ),
        "causal_evidence_status": causal_evidence_status,
        "change_attribution": causal.get("change_attribution"),
        "change_observed": causal.get("change_observed"),
        "proposal_causal_status": causal.get("causal_status"),
        "canonical_parameter": proposal.get("canonical_parameter")
        or proposal.get("parameter"),
        "action_type": proposal.get("action_type"),
        "target_plan_id": proposal.get("target_plan_id"),
        "task_id": proposal.get("task_id"),
        "other_task_id": proposal.get("other_task_id"),
        "robot_id": proposal.get("robot_id"),
        "from_robot_id": proposal.get("from_robot_id"),
        "to_robot_id": proposal.get("to_robot_id"),
        "materialization_stage": materialization_stage or None,
    }


def _append_unique_proposal(
    rows: list[dict[str, Any]],
    seen: set[tuple[str, str, str]],
    record: dict[str, Any],
) -> None:
    identity = (
        str(record.get("proposal_kind") or ""),
        str(record.get("proposal_id") or ""),
        json.dumps(
            {
                key: record.get(key)
                for key in (
                    "agent",
                    "canonical_parameter",
                    "action_type",
                    "target_plan_id",
                    "task_id",
                    "other_task_id",
                    "robot_id",
                    "from_robot_id",
                    "to_robot_id",
                )
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ),
    )
    if identity in seen:
        return
    seen.add(identity)
    rows.append(record)


def _opinion_llm_sources(opinions: list[dict[str, Any]]) -> dict[str, str]:
    sources: dict[str, str] = {}
    for opinion in opinions if isinstance(opinions, list) else []:
        if not isinstance(opinion, dict) or not opinion.get("agent_name"):
            continue
        metadata = (
            opinion.get("metadata")
            if isinstance(opinion.get("metadata"), dict)
            else {}
        )
        source = metadata.get("llm_source")
        if source is not None:
            sources[str(opinion["agent_name"])] = str(source)
    return sources


def _builder_marker(origin: str, materialization_stage: str) -> bool:
    normalized = f"{origin} {materialization_stage}".lower()
    return bool(
        _POST_JUDGE_BUILDER_STAGE in normalized
        or _POST_JUDGE_BUILDER_ORIGIN in normalized
        or (
            "post_judge" in normalized
            and "candidate_bound" in normalized
            and "builder" in normalized
        )
    )


def _is_post_judge_builder(proposal: dict[str, Any]) -> bool:
    return _builder_marker(
        str(proposal.get("proposal_origin") or ""),
        str(proposal.get("materialization_stage") or ""),
    )


def _verification_status(
    *,
    directives: list[dict[str, Any]],
    structural_actions: list[dict[str, Any]],
    improvement: float,
) -> str | None:
    proposals = [*directives, *structural_actions]
    if not proposals:
        return None
    consumed_proposals = [
        item for item in proposals if item.get("consumed") is True
    ]
    if not consumed_proposals:
        if any(
            item.get("causal_evidence_status") != "matched"
            for item in proposals
        ):
            return "causal_evidence_missing"
        return "accepted_not_consumed"
    if improvement <= 0:
        return "adopted_no_observed_gain"
    consumed_directives = [
        item
        for item in consumed_proposals
        if item.get("proposal_kind") == "parameter_directive"
    ]
    consumed_structural_actions = [
        item
        for item in consumed_proposals
        if item.get("proposal_kind") == "structural_action"
    ]
    if (
        consumed_directives
        and not consumed_structural_actions
        and all(
            item.get("isolated_counterfactual_verified") is True
            for item in consumed_directives
        )
    ):
        return "direct_verified"
    return "joint_verified"


def _row_causal_claim_scope(
    proposals: list[dict[str, Any]], *, improvement: float
) -> str:
    if not proposals:
        return "none"
    consumed_proposals = [
        item for item in proposals if item.get("consumed") is True
    ]
    if not consumed_proposals:
        if any(
            item.get("causal_evidence_status") != "matched"
            for item in proposals
        ):
            return "causal_evidence_missing"
        return "accepted_not_consumed"
    if improvement <= 0:
        return "none"
    if any(_is_post_judge_builder(item) for item in consumed_proposals):
        return "joint_validated_outcome_only"
    directives = [
        item
        for item in consumed_proposals
        if item.get("proposal_kind") == "parameter_directive"
    ]
    structural_actions = [
        item
        for item in consumed_proposals
        if item.get("proposal_kind") == "structural_action"
    ]
    if (
        directives
        and not structural_actions
        and all(
            item.get("isolated_counterfactual_verified") is True
            for item in directives
        )
    ):
        return "isolated_counterfactual_quality_effect"
    # A per-proposal mutation scope does not isolate its effect on the final
    # objective.  The end-of-round metric remains a joint association.
    return "joint_round_metric_association"


def _unique_values(rows: list[dict[str, Any]], key: str) -> list[Any]:
    values: list[Any] = []
    for row in rows:
        value = row.get(key)
        if value is None or value == "" or value in values:
            continue
        values.append(value)
    return values


def _aggregate_text(rows: list[dict[str, Any]], key: str) -> str | None:
    values = [str(item) for item in _unique_values(rows, key)]
    if not values:
        return None
    return values[0] if len(values) == 1 else "mixed"


def _aggregate_optional_bool(
    rows: list[dict[str, Any]], key: str
) -> bool | None:
    values = _unique_values(rows, key)
    if not values or any(not isinstance(item, bool) for item in values):
        return None
    return values[0] if len(values) == 1 else None


def _first_optional_bool(*values: Any) -> bool | None:
    for value in values:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
    return None


def _first(metrics: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in metrics and metrics.get(key) is not None:
            try: return float(metrics[key])
            except (TypeError, ValueError): pass
    return 0.0


def _plan_signature(plan: dict[str, Any]) -> tuple[Any, ...]:
    return (tuple(sorted((str(a.get("task_id")), str(a.get("robot_id"))) for a in plan.get("assignments", []) if isinstance(a, dict))), _task_sequences(plan), _charging_actions(plan))


def _task_sequences(plan: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted((str(item.get("robot_id")), tuple(map(str, item.get("task_sequence", [])))) for item in plan.get("robot_schedules", []) if isinstance(item, dict)))


def _charging_actions(plan: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted((str(item.get("robot_id")), tuple(str(action) for action in item.get("charging_actions", []))) for item in plan.get("robot_schedules", []) if isinstance(item, dict)))


def _assignment_change_count(before: dict[str, Any], after: dict[str, Any]) -> int:
    left = {(str(a.get("task_id")), str(a.get("robot_id"))) for a in before.get("assignments", []) if isinstance(a, dict)}
    right = {(str(a.get("task_id")), str(a.get("robot_id"))) for a in after.get("assignments", []) if isinstance(a, dict)}
    return len(left.symmetric_difference(right))
