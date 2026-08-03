"""Shared multi-candidate evaluation used by H-MARS specialist agents."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


OBJECTIVE_METRICS = {
    "dispatch": ("game_total_score", "canonical_score"),
    "deadline": ("game_deadline_satisfaction_score", "deadline_satisfaction_score"),
    "load_balance": ("game_load_balance_score", "load_balance_score"),
    "traffic_safety": ("game_traffic_safety_score", "traffic_safety_score"),
    "energy_safety": ("game_energy_safety_score", "energy_safety_score"),
    "rule_compliance": ("game_rule_compliance_score", "rule_compliance_score"),
}


def evaluate_candidate_plans(candidates: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    """Return compact, comparable evidence for every candidate plan."""
    rows = []
    for plan in candidates:
        if not isinstance(plan, dict) or not plan.get("plan_id"):
            continue
        metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
        objective_score = _first(metrics, OBJECTIVE_METRICS.get(objective, OBJECTIVE_METRICS["dispatch"]))
        base_score = _first(metrics, ("canonical_score", "game_total_score"), plan.get("total_score", 0))
        feasible = (
            metrics.get("hard_constraint_feasible") is True
            and "hard_violation_count" in metrics
            and _is_zero_number(metrics.get("hard_violation_count"))
        )
        combined = (objective_score * 0.72) + (base_score * 0.28)
        if not feasible:
            combined -= 1.0
        rows.append({
            "plan_id": str(plan.get("plan_id")),
            "strategy_name": plan.get("strategy_name"),
            "objective": objective,
            "objective_score": round(objective_score, 4),
            "base_score": round(base_score, 4),
            "agent_utility": round(combined, 4),
            "feasible": feasible,
            "assignment_count": len(plan.get("assignments", [])),
            "robot_count": len({item.get("robot_id") for item in plan.get("assignments", []) if isinstance(item, dict)}),
            "risk": _objective_risk(metrics, objective),
            "evidence": _objective_evidence(metrics, objective),
        })
    return sorted(rows, key=lambda item: (item["feasible"], item["agent_utility"]), reverse=True)


def selected_candidate(state: dict[str, Any], evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve the locally preferred candidate to a full plan payload."""
    selected_id = evaluations[0]["plan_id"] if evaluations else str((state.get("best_plan") or {}).get("plan_id", ""))
    for plan in state.get("candidate_plans", []):
        if isinstance(plan, dict) and str(plan.get("plan_id")) == selected_id:
            return deepcopy(plan)
    return deepcopy(state.get("best_plan") or {})


def enrich_candidate_analysis(
    analysis: dict[str, Any], evaluations: list[dict[str, Any]], agent_name: str, objective: str,
) -> dict[str, Any]:
    """Attach a validated selection and executable directives to an LLM analysis."""
    valid_ids = {item["plan_id"] for item in evaluations}
    raw = analysis.get("raw", {}) if isinstance(analysis.get("raw"), dict) else {}
    requested = str(raw.get("selected_plan_id") or raw.get("selected_plan") or "")
    selected_id = requested if requested in valid_ids else (evaluations[0]["plan_id"] if evaluations else None)
    directives, actions = split_optimization_guidance(raw, agent_name)
    if not directives and not actions:
        directives = default_directives(agent_name, objective, evaluations)
    analysis["selected_plan_id"] = selected_id
    analysis["candidate_evaluations"] = evaluations
    analysis["optimization_directives"] = directives
    analysis["optimization_actions"] = actions
    analysis["multi_candidate_evaluation"] = True
    analysis["reason"] = str(analysis.get("reason") or f"{agent_name} selected {selected_id} for {objective}.")
    return analysis


def apply_candidate_metadata(opinion: Any, analysis: dict[str, Any]) -> Any:
    """Make candidate choice and executable directives part of the A2A opinion."""
    selected_id = analysis.get("selected_plan_id")
    if selected_id:
        opinion.plan_id = str(selected_id)
    directives = list(analysis.get("optimization_directives", []) or [])
    actions = list(analysis.get("optimization_actions", []) or [])
    opinion.metadata.update({
        "multi_candidate_evaluation": True,
        "selected_plan_id": selected_id,
        "candidate_evaluations": analysis.get("candidate_evaluations", []),
        "optimization_directives": directives,
        "optimization_actions": actions,
        "optimization_directive_count": len(directives),
        "optimization_action_count": len(actions),
        "optimization_guidance_count": len(directives) + len(actions),
    })
    return opinion


def split_optimization_guidance(
    payload: dict[str, Any],
    fallback_agent: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize new and legacy LLM guidance into two unambiguous arrays.

    Older Agent/Judge payloads placed parameter directives in
    ``optimization_actions``.  Some payloads also mixed structural actions into
    ``optimization_directives``.  Read both fields for compatibility, then use
    ``action_type`` as the stable discriminator and never expose a mixed result.
    Final schema and feasibility validation remains the responsibility of
    ParameterValidator and OptimizationActionValidator.
    """

    raw_values: list[Any] = []
    for key in ("optimization_directives", "optimization_actions"):
        value = payload.get(key, [])
        if isinstance(value, list):
            raw_values.extend(value)
    singular = payload.get("optimization_action")
    if isinstance(singular, dict):
        raw_values.append(singular)

    directives: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for raw in raw_values:
        if not isinstance(raw, dict):
            continue
        value = dict(raw)
        if value.get("action_type"):
            if _looks_like_action(value, fallback_agent):
                actions.append(value)
        elif _looks_like_directive(value, fallback_agent):
            directives.append(value)
    return directives, actions


def default_directives(agent_name: str, objective: str, evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce bounded algorithm-changing directives when LLM actions are absent."""
    evidence = evaluations[0].get("evidence", {}) if evaluations else {}
    selected = evaluations[0].get("plan_id") if evaluations else None
    common = {"agent": agent_name, "reason": f"Improve {objective} after comparing all candidates.",
              "evidence": {"selected_plan_id": selected, **evidence}, "confidence": 0.78}
    mapping = {
        "deadline": [
            {**common, "target": "mrta", "parameter": "global_load_penalty", "operation": "set", "value": 0.015,
             "expected_effect": "Relax an over-constrained cross-wave cap and regenerate deadline-capable task sequences."},
        ],
        "load_balance": [
            {**common, "target": "mrta", "parameter": "global_load_penalty", "operation": "set", "value": 0.015,
             "expected_effect": "Replace the over-constrained baseline with the validated repository-wide load default."},
        ],
        "traffic_safety": [
            {**common, "target": "mapf", "parameter": "max_time", "operation": "increase", "value": 100,
             "expected_effect": "Allow MAPF to search safer priority-respecting paths."},
            {**common, "target": "traffic", "parameter": "critical_conflict_threshold", "operation": "decrease", "value": 1,
             "expected_effect": "Trigger replanning for lower conflict counts."},
        ],
        "energy_safety": [
            {**common, "target": "mrta", "parameter": "low_battery_threshold", "operation": "increase", "value": 15,
             "expected_effect": "Prevent unsafe low-battery task assignment."},
            {**common, "target": "charging", "parameter": "reserve_battery", "operation": "increase", "value": 5,
             "expected_effect": "Insert safer charging actions before battery exhaustion."},
        ],
        "rule_compliance": [
            {**common, "target": "game_scoring", "parameter": "rule_compliance_weight", "operation": "increase", "value": 0.02,
             "expected_effect": "Prefer compliant candidates during algorithm-validated selection."},
        ],
        "dispatch": [
            {**common, "target": "mrta", "parameter": "global_load_penalty", "operation": "set", "value": 0.015,
             "expected_effect": "Regenerate a distinct global task assignment using the multi-agent compromise."},
        ],
    }
    return mapping.get(objective, [])


def candidate_prompt_contract(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "candidate_plans": evaluations,
        "required_output": {
            "selected_plan_id": "must be one supplied plan_id",
            "risk": "objective-specific risk summary",
            "reason": "selection reason grounded in metrics",
            "suggestion": "algorithm change",
            "optimization_directives": (
                "parameter-only OptimizationDirective[]; each item contains "
                "agent,target,parameter,operation,value,reason,evidence,confidence,expected_effect"
            ),
            "optimization_actions": (
                "structural-only OptimizationAction[]; each item contains agent,action_type,"
                "target_plan_id,reason,evidence,confidence,expected_effect and the references "
                "required by REASSIGN_TASK/SWAP_TASK_ORDER/INSERT_CHARGE/SET_MAPF_PRIORITY"
            ),
            "guidance_contract": (
                "Never place parameter directives in optimization_actions and never place "
                "action_type objects in optimization_directives. Use [] when absent."
            ),
        },
    }


def _looks_like_directive(item: Any, fallback_agent: str) -> bool:
    if not isinstance(item, dict):
        return False
    required = {"target", "parameter", "operation", "value", "reason"}
    if not required.issubset(item):
        return False
    item.setdefault("agent", fallback_agent)
    item.setdefault("evidence", {})
    item.setdefault("confidence", 0.7)
    item.setdefault("expected_effect", "Improve algorithm-validated schedule quality.")
    return True


def _looks_like_action(item: Any, fallback_agent: str) -> bool:
    if not isinstance(item, dict):
        return False
    if not {"action_type", "reason"}.issubset(item):
        return False
    item.setdefault("agent", fallback_agent)
    item.setdefault("evidence", {})
    item.setdefault("confidence", 0.7)
    item.setdefault("expected_effect", "Improve the validated schedule structure.")
    return True


def _objective_evidence(metrics: dict[str, Any], objective: str) -> dict[str, Any]:
    keys = {
        "deadline": ["deadline_satisfaction_score", "game_deadline_satisfaction_score", "assigned_task_count", "unassigned_task_count"],
        "load_balance": ["game_load_balance_score", "load_balance_score", "idle_robot_count", "assigned_task_count"],
        "traffic_safety": ["game_traffic_safety_score", "traffic_conflict_count", "traffic_severity_score", "deadlock_risk_count"],
        "energy_safety": ["game_energy_safety_score", "energy_risk_score", "energy_low_battery_robot_count", "queue_for_charging_count"],
        "rule_compliance": ["game_rule_compliance_score", "rule_compliance_score", "rule_violation_count", "rule_critical_violation_count"],
        "dispatch": ["game_total_score", "completion_rate", "assigned_task_count", "unassigned_task_count"],
    }.get(objective, ["game_total_score"])
    return {key: metrics.get(key) for key in keys if key in metrics}


def _objective_risk(metrics: dict[str, Any], objective: str) -> str:
    evidence = _objective_evidence(metrics, objective)
    if objective == "traffic_safety" and (_num(evidence.get("traffic_conflict_count")) > 0 or _num(evidence.get("traffic_severity_score")) > 2): return "traffic_conflict"
    if objective == "energy_safety" and (_num(evidence.get("energy_risk_score")) > .4 or _num(evidence.get("energy_low_battery_robot_count")) > 0): return "battery_unsustainable"
    if objective == "rule_compliance" and (_num(evidence.get("rule_violation_count")) > 0 or _num(evidence.get("rule_critical_violation_count")) > 0): return "rule_violation"
    if objective == "deadline" and _num(evidence.get("deadline_satisfaction_score"), 1) < .8: return "deadline_miss"
    if objective == "load_balance" and _first(metrics, OBJECTIVE_METRICS["load_balance"]) < .75: return "load_imbalance"
    return "low"


def _first(metrics: dict[str, Any], keys: tuple[str, ...], fallback: Any = 0.0) -> float:
    for key in keys:
        if key in metrics and metrics.get(key) is not None:
            return _num(metrics.get(key))
    return _num(fallback)


def _num(value: Any, default: float = 0.0) -> float:
    try: return default if value is None else float(value)
    except (TypeError, ValueError): return default


def _is_zero_number(value: Any) -> bool:
    try:
        return value is not None and float(value) == 0
    except (TypeError, ValueError):
        return False
