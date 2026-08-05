"""Shared multi-candidate evaluation used by H-MARS specialist agents."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from hmars.core.plan_fingerprints import build_execution_fingerprint
from hmars.core.run_evidence import plan_version_for


OBJECTIVE_METRICS = {
    "dispatch": ("game_total_score", "canonical_score"),
    "deadline": ("game_deadline_satisfaction_score", "deadline_satisfaction_score"),
    "load_balance": ("game_load_balance_score", "load_balance_score"),
    "traffic_safety": ("game_traffic_safety_score", "traffic_safety_score"),
    "energy_safety": ("game_energy_safety_score", "energy_safety_score"),
    "rule_compliance": ("game_rule_compliance_score", "rule_compliance_score"),
}

CANDIDATE_EVIDENCE_SCHEMA_VERSION = "candidate_evidence_v4"

_OBJECTIVE_METRIC_SNAPSHOT_KEYS = {
    "deadline": (
        "game_deadline_satisfaction_score",
        "deadline_satisfaction_score",
        "deadline_satisfaction_normalized",
        "total_task_count",
        "completed_task_count",
        "on_time_task_count",
        "late_task_count",
        "total_lateness",
        "average_lateness",
        "max_lateness",
    ),
    "load_balance": (
        "game_load_balance_score",
        "load_balance_score",
        "assigned_task_count",
        "unassigned_task_count",
        "robot_count",
        "active_robot_count",
        "assignment_distribution",
    ),
}


def evaluate_candidate_plans(
    candidates: list[dict[str, Any]],
    objective: str,
    *,
    tasks: list[Any] | None = None,
) -> list[dict[str, Any]]:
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
        integrity = candidate_evaluation_integrity(
            plan, objective, tasks=tasks
        )
        rows.append({
            "plan_id": str(plan.get("plan_id")),
            "plan_version": integrity["plan_version"],
            "candidate_identity_hash": integrity["candidate_identity_hash"],
            "candidate_fingerprint": integrity["candidate_fingerprint"],
            "metric_snapshot": integrity["metric_snapshot"],
            "metric_snapshot_hash": integrity["metric_snapshot_hash"],
            "task_evidence_hash": integrity["task_evidence_hash"],
            "task_evidence_count": integrity["task_evidence_count"],
            "evidence_schema_version": CANDIDATE_EVIDENCE_SCHEMA_VERSION,
            "strategy_name": plan.get("strategy_name"),
            "objective": objective,
            "objective_score": round(objective_score, 4),
            "base_score": round(base_score, 4),
            "agent_utility": round(combined, 4),
            "feasible": feasible,
            "assignment_count": len(plan.get("assignments", [])),
            "robot_count": len({item.get("robot_id") for item in plan.get("assignments", []) if isinstance(item, dict)}),
            "risk": _objective_risk(metrics, objective),
            "evidence": _objective_evidence(metrics, objective, plan),
        })
    return sorted(rows, key=lambda item: (item["feasible"], item["agent_utility"]), reverse=True)


def candidate_plan_evidence_fingerprint(plan: dict[str, Any]) -> str:
    """Hash executable semantics without conflating identity or forecasts.

    The canonical core fingerprint covers assignment wave/timing/path,
    task-record, charging, and terminal-egress semantics while deliberately
    excluding derived ``battery_curve`` and aggregate route projections.  The
    candidate evidence layer adds the MAPF priority override consumed by the
    next path-planning call plus task/assignment statuses.  Plan ID and version
    are intentionally validated through a separate identity hash.
    """

    execution_fingerprint = build_execution_fingerprint(plan)
    if not execution_fingerprint:
        return ""
    metrics = plan.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    assignments = [
        {
            "task_id": item.get("task_id"),
            "wave_id": item.get("wave_id"),
            "status": item.get("status"),
        }
        for item in plan.get("assignments", [])
        if isinstance(item, dict)
    ]
    task_records = [
        {
            "task_id": item.get("task_id"),
            "wave_id": item.get("wave_id"),
            "status": item.get("status"),
        }
        for item in plan.get("task_records", [])
        if isinstance(item, dict)
    ]
    return _stable_hash(
        {
            "schema_version": CANDIDATE_EVIDENCE_SCHEMA_VERSION,
            "execution_fingerprint": execution_fingerprint,
            "plan_scope": plan.get("plan_scope") or "single_wave",
            "wave_ids": sorted(str(item) for item in plan.get("wave_ids", [])),
            "assignment_execution_state": sorted(
                assignments,
                key=lambda item: (
                    str(item.get("task_id") or ""),
                    str(item.get("wave_id") or ""),
                ),
            ),
            "task_record_execution_state": sorted(
                task_records,
                key=lambda item: str(item.get("task_id") or ""),
            ),
            "mapf_priority_overrides": _stable_mapping(
                metrics.get("mapf_priority_overrides", {})
            ),
        }
    )


def candidate_evaluation_integrity(
    plan: dict[str, Any],
    objective: str,
    *,
    tasks: list[Any] | None = None,
) -> dict[str, Any]:
    """Build identity, executable, metric, and task-evidence bindings."""

    version = _plan_version(plan)
    metric_snapshot = candidate_metric_snapshot(plan, objective)
    task_snapshot = candidate_task_evidence_snapshot(plan, tasks=tasks)
    return {
        "plan_version": version,
        "candidate_identity_hash": _stable_hash(
            {"plan_id": str(plan.get("plan_id") or ""), "plan_version": version}
        ),
        "candidate_fingerprint": candidate_plan_evidence_fingerprint(plan),
        "metric_snapshot": metric_snapshot,
        "metric_snapshot_hash": _stable_hash(metric_snapshot),
        "task_evidence_hash": _stable_hash(task_snapshot),
        "task_evidence_count": len(task_snapshot.get("tasks", [])),
    }


def candidate_metric_snapshot(
    plan: dict[str, Any], objective: str
) -> dict[str, Any]:
    """Return the objective metrics whose values justified an Agent vote."""

    metrics = plan.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    keys = _OBJECTIVE_METRIC_SNAPSHOT_KEYS.get(
        objective,
        (*OBJECTIVE_METRICS.get(objective, OBJECTIVE_METRICS["dispatch"]),),
    )
    objective_score = _first(
        metrics,
        OBJECTIVE_METRICS.get(objective, OBJECTIVE_METRICS["dispatch"]),
    )
    feasible = (
        metrics.get("hard_constraint_feasible") is True
        and "hard_violation_count" in metrics
        and _is_zero_number(metrics.get("hard_violation_count"))
    )
    return {
        "objective": objective,
        "objective_score": round(objective_score, 4),
        "risk": _objective_risk(metrics, objective),
        "feasible": feasible,
        "hard_constraint_feasible": metrics.get(
            "hard_constraint_feasible"
        ),
        "hard_violation_count": metrics.get("hard_violation_count"),
        "metrics": {
            key: deepcopy(metrics.get(key)) for key in keys if key in metrics
        },
    }


def candidate_task_evidence_snapshot(
    plan: dict[str, Any], *, tasks: list[Any] | None = None
) -> dict[str, Any]:
    """Normalize task inputs shared by plan records and current WES tasks."""

    records = [
        item for item in plan.get("task_records", []) if isinstance(item, dict)
    ]
    assignment_rows = [
        item for item in plan.get("assignments", []) if isinstance(item, dict)
    ]
    task_ids = sorted(
        {
            str(item.get("task_id"))
            for item in [*records, *assignment_rows]
            if item.get("task_id")
        }
    )
    if records:
        if tasks is None:
            rows = [_task_record_input(item) for item in records]
        else:
            current = {
                str(item.get("task_id")): item
                for raw in tasks
                for item in [_as_mapping(raw)]
                if item.get("task_id")
            }
            rows = [
                _task_input(current.get(task_id, {"task_id": task_id}))
                for task_id in task_ids
            ]
        mode = "global_task_input"
    else:
        rows = [
            {
                "task_id": str(item.get("task_id") or ""),
                "order_id": item.get("order_id"),
            }
            for item in assignment_rows
        ]
        mode = "legacy_assignment_identity"
    return {
        "schema_version": CANDIDATE_EVIDENCE_SCHEMA_VERSION,
        "mode": mode,
        "tasks": sorted(rows, key=lambda item: str(item.get("task_id") or "")),
    }


def _task_record_input(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": item.get("task_id"),
        "order_id": item.get("order_id"),
        "pickup": _position(item.get("pickup")),
        "delivery": _position(item.get("delivery")),
        "deadline": item.get("deadline"),
        "release_time": item.get("release_time", 0),
    }


def _task_input(item: dict[str, Any]) -> dict[str, Any]:
    metadata = item.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    return {
        "task_id": item.get("task_id"),
        "order_id": item.get("order_id"),
        "pickup": _position(item.get("pickup_location")),
        "delivery": _position(item.get("delivery_location")),
        "deadline": item.get("deadline"),
        "required_payload": item.get("required_payload"),
        "priority": item.get("priority"),
        "status": item.get("status"),
        "assigned_robot_id": item.get("assigned_robot_id"),
        "release_time": metadata.get(
            "release_time", metadata.get("created_time", 0)
        ),
        # WES derives effective priority, order type, fragility, weight and
        # other business semantics into metadata.  Hash the complete stable
        # mapping so an Agent vote cannot be replayed after any of those task
        # inputs changes.
        "metadata": _stable_mapping(metadata),
    }


def _plan_version(plan: dict[str, Any]) -> Any:
    metrics = plan.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    return (
        plan.get("plan_version")
        or metrics.get("plan_version")
        or plan_version_for(str(plan.get("plan_id") or ""))
    )


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _position(value: Any) -> dict[str, Any] | None:
    item = _as_mapping(value)
    if not item or "x" not in item or "y" not in item:
        return None
    return {"x": item.get("x"), "y": item.get("y")}


def _stable_mapping(value: Any) -> dict[str, Any]:
    return {
        str(key): deepcopy(item)
        for key, item in sorted(
            value.items(), key=lambda pair: str(pair[0])
        )
    } if isinstance(value, dict) else {"__invalid__": type(value).__name__}


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
        selected_evaluations = _selected_evaluations(evaluations, selected_id)
        directives, actions = default_guidance(
            agent_name,
            objective,
            selected_evaluations,
        )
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


def default_guidance(
    agent_name: str,
    objective: str,
    evaluations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Produce evidence-conditioned fallback guidance.

    The fallback is deliberately conservative.  A specialist emits nothing
    when its observed risk is absent, and it never describes a detector or
    validator parameter as though it could mutate a schedule.
    """

    evidence = evaluations[0].get("evidence", {}) if evaluations else {}
    selected = evaluations[0].get("plan_id") if evaluations else None
    strategy = str(evaluations[0].get("strategy_name") or "") if evaluations else ""
    common = {"agent": agent_name, "reason": f"Improve {objective} after comparing all candidates.",
              "evidence": {"selected_plan_id": selected, **evidence}, "confidence": 0.78}
    directives: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    if objective == "traffic_safety":
        path_failures = _num(evidence.get("path_failed_count")) + _num(
            evidence.get("terminal_egress_failed_count")
        )
        conflicts = _num(evidence.get("traffic_conflict_count"))
        if path_failures > 0:
            directives.append(
                {
                    **common,
                    "target": "mapf",
                    "parameter": "max_time",
                    "operation": "increase",
                    "value": 100,
                    "expected_effect": (
                        "Expand the deterministic MAPF feasibility search horizon "
                        "for observed path failures."
                    ),
                }
            )
        if conflicts > 0:
            directives.append(
                {
                    **common,
                    "target": "traffic",
                    "parameter": "critical_conflict_threshold",
                    "operation": "decrease",
                    "value": 1,
                    "expected_effect": (
                        "Escalate classification of observed traffic conflicts for "
                        "the next validated planning decision."
                    ),
                }
            )
    elif objective == "energy_safety":
        action_evidence = evidence.get("energy_action_candidate")
        if isinstance(action_evidence, dict):
            actions.append(
                {
                    "agent": agent_name,
                    "action_type": "INSERT_CHARGE",
                    "target_plan_id": selected,
                    "task_id": action_evidence.get("task_id"),
                    "robot_id": action_evidence.get("robot_id"),
                    "charger_id": action_evidence.get("charger_id"),
                    "charging_position": action_evidence.get("charging_position"),
                    "target_battery": action_evidence.get("target_battery", 90.0),
                    "reason": (
                        "Insert a validated charging interval before the evidenced "
                        "post-route battery risk."
                    ),
                    "evidence": {
                        "selected_plan_id": selected,
                        **action_evidence,
                    },
                    "confidence": 0.78,
                    "expected_effect": (
                        "Add an executable charging action, then rerun MAPF, energy "
                        "validation, and scoring."
                    ),
                }
            )
    elif objective in {"deadline", "load_balance"} and strategy == "game_balanced":
        score_key = (
            "game_deadline_satisfaction_score"
            if objective == "deadline"
            else "game_load_balance_score"
        )
        threshold = 0.80 if objective == "deadline" else 0.75
        observed = _num(evidence.get(score_key), 1.0)
        if observed < threshold:
            directives.append(
                {
                    **common,
                    "target": "mrta",
                    "parameter": "global_load_penalty",
                    "operation": "increase",
                    "value": 0.01,
                    "expected_effect": (
                        "Continuously penalize cross-wave load in the game-balanced "
                        "allocator without enabling a hidden capacity constraint."
                    ),
                }
            )
    elif objective == "dispatch" and _num(evidence.get("unassigned_task_count")) > 0:
        directives.append(
            {
                **common,
                "target": "mrta",
                "parameter": "max_tasks_per_robot",
                "operation": "increase",
                "value": 1,
                "expected_effect": (
                    "Increase bounded MRTA assignment capacity for observed "
                    "unassigned tasks."
                ),
            }
        )
    return directives, actions


def default_directives(
    agent_name: str,
    objective: str,
    evaluations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Backward-compatible parameter-only view of fallback guidance."""

    return default_guidance(agent_name, objective, evaluations)[0]


def default_actions(
    agent_name: str,
    objective: str,
    evaluations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return fallback structural actions separately from parameters."""

    return default_guidance(agent_name, objective, evaluations)[1]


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


def _objective_evidence(
    metrics: dict[str, Any],
    objective: str,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    keys = {
        "deadline": ["deadline_satisfaction_score", "game_deadline_satisfaction_score", "assigned_task_count", "unassigned_task_count"],
        "load_balance": ["game_load_balance_score", "load_balance_score", "idle_robot_count", "assigned_task_count"],
        "traffic_safety": [
            "game_traffic_safety_score",
            "traffic_conflict_count",
            "traffic_severity_score",
            "deadlock_risk_count",
            "path_failed_count",
            "terminal_egress_failed_count",
        ],
        "energy_safety": ["game_energy_safety_score", "energy_risk_score", "energy_low_battery_robot_count", "queue_for_charging_count"],
        "rule_compliance": ["game_rule_compliance_score", "rule_compliance_score", "rule_violation_count", "rule_critical_violation_count"],
        "dispatch": ["game_total_score", "completion_rate", "assigned_task_count", "unassigned_task_count"],
    }.get(objective, ["game_total_score"])
    evidence = {key: metrics.get(key) for key in keys if key in metrics}
    if objective == "energy_safety" and isinstance(plan, dict):
        action_candidate = _energy_action_candidate(plan, metrics)
        if action_candidate is not None:
            evidence["energy_action_candidate"] = action_candidate
    return evidence


def _selected_evaluations(
    evaluations: list[dict[str, Any]], selected_id: str | None
) -> list[dict[str, Any]]:
    if not selected_id:
        return evaluations
    return sorted(
        evaluations,
        key=lambda item: str(item.get("plan_id") or "") != str(selected_id),
    )


def _energy_action_candidate(
    plan: dict[str, Any], metrics: dict[str, Any]
) -> dict[str, Any] | None:
    """Build one complete, referenced charge action or fail closed."""

    assignments = {
        str(item.get("task_id")): str(item.get("robot_id"))
        for item in plan.get("assignments", [])
        if isinstance(item, dict) and item.get("task_id") and item.get("robot_id")
    }
    # ChargingService writes this key for every newly analyzed plan.  Its
    # explicit ``None`` value is a fail-closed result: downstream Agents must
    # not recover a station by inspecting unrelated historical charge actions.
    if "energy_action_candidate" in metrics:
        candidate = metrics.get("energy_action_candidate")
        if not isinstance(candidate, dict):
            return None
        task_id = str(candidate.get("task_id") or "")
        robot_id = str(candidate.get("robot_id") or "")
        charger_id = str(candidate.get("charger_id") or "").strip()
        position = candidate.get("charging_position")
        distance = candidate.get("static_path_distance")
        if (
            not task_id
            or not robot_id
            or assignments.get(task_id) != robot_id
            or not charger_id
            or not isinstance(position, dict)
            or not {"x", "y"}.issubset(position)
            or isinstance(distance, bool)
            or not isinstance(distance, int)
            or distance < 0
            or candidate.get("registered") is not True
            or candidate.get("available") is not True
            or candidate.get("reachable") is not True
        ):
            return None
        return deepcopy(candidate)

    # Compatibility path for historical plans that predate the canonical
    # resource-bound evidence.  Production plans never enter this branch.
    schedules = [
        item for item in plan.get("robot_schedules", []) if isinstance(item, dict)
    ]
    charging_positions: list[dict[str, Any]] = []
    for schedule in schedules:
        for action in schedule.get("charging_actions", []) or []:
            if not isinstance(action, dict):
                continue
            position = action.get("charging_position")
            if isinstance(position, dict) and {"x", "y"}.issubset(position):
                charging_positions.append(
                    {"x": int(position["x"]), "y": int(position["y"])}
                )
    if not charging_positions:
        return None
    unique_positions = {
        (item["x"], item["y"]): item for item in charging_positions
    }
    position = unique_positions[sorted(unique_positions)[0]]

    details = [
        item
        for item in metrics.get("energy_robot_details", []) or []
        if isinstance(item, dict)
        and item.get("segment_type", "task_assignment") == "task_assignment"
        and int(item.get("applied_planned_charging_actions", 0) or 0) == 0
    ]
    severity = {"infeasible": 0, "critical": 1, "low_battery": 2, "warning": 3}
    details.sort(
        key=lambda item: (
            severity.get(str(item.get("risk_level") or ""), 9),
            float(
                item["remaining_battery"]
                if item.get("remaining_battery") is not None
                else 101.0
            ),
            int(
                item["sequence_index"]
                if item.get("sequence_index") is not None
                else 10**9
            ),
            str(item.get("task_id") or ""),
        )
    )
    for detail in details:
        risk_level = str(detail.get("risk_level") or "")
        if risk_level not in severity and detail.get("feasible") is not False:
            continue
        task_id = str(detail.get("task_id") or "")
        robot_id = str(detail.get("robot_id") or "")
        if not task_id or not robot_id or assignments.get(task_id) != robot_id:
            continue
        return {
            "task_id": task_id,
            "robot_id": robot_id,
            "charging_position": position,
            "target_battery": 90.0,
            "risk_level": risk_level or "infeasible",
            "remaining_battery": detail.get("remaining_battery"),
            "battery_before": detail.get("battery_before"),
            "sequence_index": detail.get("sequence_index"),
            "evidence_source": "energy_robot_details",
        }
    return None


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
