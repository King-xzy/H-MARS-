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


def build_agent_contribution_report(
    baseline: dict[str, Any], final_plan: dict[str, Any], trace: dict[str, Any], opinions: list[dict[str, Any]], judge: dict[str, Any],
) -> dict[str, Any]:
    before = baseline.get("metrics", {}) if isinstance(baseline.get("metrics"), dict) else {}
    after = final_plan.get("metrics", {}) if isinstance(final_plan.get("metrics"), dict) else {}
    accepted_by_agent: dict[str, list[dict[str, Any]]] = {}
    for round_item in trace.get("rounds", []):
        if not round_item.get("adopted"):
            continue
        for directive in round_item.get("accepted_parameter_directives", []):
            if isinstance(directive, dict):
                accepted_by_agent.setdefault(str(directive.get("agent", "unknown")), []).append(directive)
    rows = []
    for agent, (objective, keys, direction) in AGENT_METRICS.items():
        before_value = _first(before, keys)
        after_value = _first(after, keys)
        raw_change = after_value - before_value
        improvement = raw_change if direction == "increase" else -raw_change
        percent = (improvement / abs(before_value) * 100) if abs(before_value) > 1e-9 else (100.0 if improvement > 0 else 0.0)
        directives = accepted_by_agent.get(agent, [])
        rows.append({
            "agent_name": agent, "objective": objective,
            "before": round(before_value, 4), "after": round(after_value, 4),
            "absolute_improvement": round(improvement, 4), "improvement_percent": round(percent, 2),
            "accepted_directive_count": len(directives),
            "accepted_parameters": [item.get("canonical_parameter") for item in directives],
            "effective": bool(directives and improvement > 0),
            "claim": _claim(agent, objective, percent, improvement, bool(directives)),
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
        "joint_outcome": (
            "multi_agent_compromise_improved_validated_score"
            if structural and after_score > before_score
            else "multi_agent_guidance_was_evaluated_without_claiming_unmeasured_benefit"
        ),
        "contributions": rows,
        "effective_agent_count": sum(bool(item["effective"]) for item in rows),
        "evidence_policy": "A contribution is effective only when its parameter directive was accepted in an adopted round and its objective metric improved.",
    }


def save_agent_contribution_report(report: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    target = resolve_output_path(output_dir); target.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    path = target / f"agent_contribution_report_{timestamp}.json"
    path.write_text(json.dumps(to_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def _claim(agent: str, objective: str, percent: float, improvement: float, accepted: bool) -> str:
    if accepted and improvement > 0: return f"{agent} improved {objective} by {percent:.2f}% after an accepted algorithm parameter change."
    if accepted: return f"{agent} changed algorithm parameters, but measured {objective} did not improve; no positive contribution is claimed."
    return f"{agent} was evaluated, but no directive was accepted in the final adopted plan."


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
