"""Canonical fingerprints for executable plan semantics.

Runtime plan identifiers are audit/version labels, not proof that execution
changed. This module is the single implementation used by the simulator and
research campaign. It separates schedule semantics from time-expanded
geometry, then combines both into an authoritative execution fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from hmars.core.models import SchedulePlan


PLAN_FINGERPRINT_SCHEMA_VERSION = "executable_schedule_path_v3"
ExecutionFingerprintComparison = Literal["equal", "changed", "unverifiable"]


def build_schedule_fingerprint(
    plan: SchedulePlan | Mapping[str, Any],
) -> str | None:
    """Hash authoritative allocation, timing, energy-action, and resource semantics.

    ``RobotTaskSequence.battery_curve`` is deliberately excluded because it is
    a derived forecast. Its container is still validated by ``_plan_payload``
    so malformed external evidence fails closed, but forecast-only drift does
    not manufacture an executable plan change.
    """

    payload = _plan_payload(plan)
    if payload is None or not _has_executable_structure(payload):
        return None
    assignments = [
        {
            "task_id": item.get("task_id"),
            "order_id": item.get("order_id"),
            "wave_id": item.get("wave_id"),
            "robot_id": item.get("robot_id"),
            "planned_start_time": item.get("planned_start_time"),
            "planned_end_time": item.get("planned_end_time"),
        }
        for item in _mapping_rows(payload.get("assignments"))
    ]
    task_records = [
        {
            "task_id": item.get("task_id"),
            "order_id": item.get("order_id"),
            "wave_id": item.get("wave_id"),
            "pickup": _position(item.get("pickup")),
            "delivery": _position(item.get("delivery")),
            "assigned_robot": item.get("assigned_robot"),
            "release_time": item.get("release_time"),
            "deadline": item.get("deadline"),
            "planned_start_time": item.get("planned_start_time"),
            "planned_end_time": item.get("planned_end_time"),
        }
        for item in _mapping_rows(payload.get("task_records"))
    ]
    robot_schedules: list[dict[str, Any]] = []
    for item in _mapping_rows(payload.get("robot_schedules")):
        charging_actions = [
            {
                "planned_start_time": action.get("planned_start_time"),
                "planned_end_time": action.get("planned_end_time"),
                "battery_before": action.get("battery_before"),
                "battery_after": action.get("battery_after"),
                "charging_position": _position(
                    action.get("charging_position")
                ),
                **(
                    {"charger_id": action.get("charger_id").strip()}
                    if isinstance(action.get("charger_id"), str)
                    and action.get("charger_id").strip()
                    else {}
                ),
                **(
                    {"anchor_task_id": action.get("anchor_task_id").strip()}
                    if isinstance(action.get("anchor_task_id"), str)
                    and action.get("anchor_task_id").strip()
                    else {}
                ),
            }
            for action in _mapping_rows(item.get("charging_actions"))
        ]
        egress = item.get("terminal_egress")
        robot_schedules.append(
            {
                "robot_id": item.get("robot_id"),
                # Ordering is executable and therefore must not be sorted.
                "task_sequence": list(item.get("task_sequence", []) or []),
                "planned_start_time": item.get("planned_start_time"),
                "planned_end_time": item.get("planned_end_time"),
                "charging_actions": charging_actions,
                "terminal_egress": (
                    {
                        # IDs/provenance are version labels, not execution.
                        "robot_id": egress.get("robot_id"),
                        "after_task_id": egress.get("after_task_id"),
                        "planned_start_time": egress.get(
                            "planned_start_time"
                        ),
                        "planned_end_time": egress.get("planned_end_time"),
                        "destination_type": egress.get("destination_type"),
                        "destination_id": egress.get("destination_id"),
                        "destination_position": _position(
                            egress.get("destination_position")
                        ),
                        "hold_until": egress.get("hold_until"),
                        "expected_movement_edges": egress.get(
                            "expected_movement_edges"
                        ),
                        "expected_energy_consumption": egress.get(
                            "expected_energy_consumption"
                        ),
                    }
                    if isinstance(egress, Mapping)
                    else None
                ),
            }
        )
    return _hash(
        {
            "schema_version": PLAN_FINGERPRINT_SCHEMA_VERSION,
            "layer": "schedule",
            "assignments": sorted(
                assignments,
                key=lambda item: (
                    str(item["task_id"]),
                    str(item["robot_id"]),
                ),
            ),
            "task_records": sorted(
                task_records,
                key=lambda item: str(item["task_id"]),
            ),
            "robot_schedules": sorted(
                robot_schedules,
                key=lambda item: str(item["robot_id"]),
            ),
        }
    )


def build_path_fingerprint(
    plan: SchedulePlan | Mapping[str, Any],
) -> str | None:
    """Hash authoritative assignment and terminal-egress path geometry.

    The aggregate ``RobotTaskSequence.route`` is a projection rebuilt from
    assignment and terminal-egress paths. It is validated but excluded from
    the digest so projection-only differences cannot count as replanning.
    """

    payload = _plan_payload(plan)
    if payload is None or not _has_executable_structure(payload):
        return None
    assignments = [
        {
            "task_id": item.get("task_id"),
            "robot_id": item.get("robot_id"),
            "path": _path(item.get("path")),
        }
        for item in _mapping_rows(payload.get("assignments"))
    ]
    robot_paths: list[dict[str, Any]] = []
    for item in _mapping_rows(payload.get("robot_schedules")):
        egress = item.get("terminal_egress")
        robot_paths.append(
            {
                "robot_id": item.get("robot_id"),
                "terminal_egress_path": (
                    _path(egress.get("path"))
                    if isinstance(egress, Mapping)
                    else []
                ),
            }
        )
    return _hash(
        {
            "schema_version": PLAN_FINGERPRINT_SCHEMA_VERSION,
            "layer": "path",
            "assignments": sorted(
                assignments,
                key=lambda item: (
                    str(item["task_id"]),
                    str(item["robot_id"]),
                ),
            ),
            "robot_paths": sorted(
                robot_paths,
                key=lambda item: str(item["robot_id"]),
            ),
        }
    )


def build_execution_fingerprint(
    plan: SchedulePlan | Mapping[str, Any],
) -> str | None:
    """Return the authoritative digest used to decide runtime plan changes."""

    return plan_fingerprint_layers(plan)["execution_fingerprint"]


def compare_execution_fingerprints(
    current_plan: SchedulePlan | Mapping[str, Any],
    proposed_plan: SchedulePlan | Mapping[str, Any],
) -> ExecutionFingerprintComparison:
    """Compare executable semantics without conflating invalid with equal."""

    current = build_execution_fingerprint(current_plan)
    proposed = build_execution_fingerprint(proposed_plan)
    if current is None or proposed is None:
        return "unverifiable"
    return "equal" if current == proposed else "changed"


def plan_fingerprint_layers(
    plan: SchedulePlan | Mapping[str, Any],
) -> dict[str, str | None]:
    """Build every layer for persistence and audit comparisons."""

    schedule = build_schedule_fingerprint(plan)
    path = build_path_fingerprint(plan)
    execution = (
        _hash(
            {
                "schema_version": PLAN_FINGERPRINT_SCHEMA_VERSION,
                "schedule_fingerprint": schedule,
                "path_fingerprint": path,
            }
        )
        if schedule is not None and path is not None
        else None
    )
    return {
        "schedule_fingerprint": schedule,
        "path_fingerprint": path,
        "execution_fingerprint": execution,
    }


def stamp_plan_fingerprints(plan: SchedulePlan) -> SchedulePlan:
    """Attach canonical layers while retaining the legacy alias."""

    layers = plan_fingerprint_layers(plan)
    plan.metrics.update(layers)
    # Backwards-compatible name with one canonical definition everywhere.
    plan.metrics["plan_fingerprint"] = layers["execution_fingerprint"]
    plan.metrics["plan_fingerprint_schema_version"] = (
        PLAN_FINGERPRINT_SCHEMA_VERSION
    )
    return plan


def _plan_payload(
    plan: SchedulePlan | Mapping[str, Any],
) -> Mapping[str, Any] | None:
    if isinstance(plan, SchedulePlan):
        return plan.model_dump(mode="json")
    if not isinstance(plan, Mapping) or not _valid_plan_payload(plan):
        return None
    return plan


def _valid_plan_payload(payload: Mapping[str, Any]) -> bool:
    """Reject damaged containers instead of hashing a silently empty plan."""

    assignments = _strict_mapping_rows(payload.get("assignments"))
    task_records = _strict_mapping_rows(payload.get("task_records"))
    robot_schedules = _strict_mapping_rows(payload.get("robot_schedules"))
    if assignments is None or task_records is None or robot_schedules is None:
        return False
    for item in assignments:
        if not _nonempty_text(item.get("task_id")) or not _nonempty_text(
            item.get("robot_id")
        ):
            return False
        if not _path_container_valid(item.get("path")):
            return False
    for item in task_records:
        if not _nonempty_text(item.get("task_id")):
            return False
        if not _optional_position_valid(item.get("pickup")):
            return False
        if not _optional_position_valid(item.get("delivery")):
            return False
    for item in robot_schedules:
        if not _nonempty_text(item.get("robot_id")):
            return False
        sequence = item.get("task_sequence")
        if sequence is not None and (
            not _is_sequence(sequence)
            or any(not _nonempty_text(value) for value in sequence)
        ):
            return False
        if not _path_container_valid(item.get("route")):
            return False
        charging_actions = _strict_mapping_rows(item.get("charging_actions"))
        battery_curve = _strict_mapping_rows(item.get("battery_curve"))
        if charging_actions is None or battery_curve is None:
            return False
        if any(
            not _optional_position_valid(action.get("charging_position"))
            for action in charging_actions
        ):
            return False
        if any(
            action.get("charger_id") is not None
            and (
                not isinstance(action.get("charger_id"), str)
                or not action.get("charger_id").strip()
            )
            for action in charging_actions
        ):
            return False
        if any(
            action.get("anchor_task_id") is not None
            and (
                not isinstance(action.get("anchor_task_id"), str)
                or not action.get("anchor_task_id").strip()
            )
            for action in charging_actions
        ):
            return False
        egress = item.get("terminal_egress")
        if egress is not None:
            if not isinstance(egress, Mapping):
                return False
            if not _nonempty_text(egress.get("robot_id")):
                return False
            if not _nonempty_text(egress.get("after_task_id")):
                return False
            if not _path_container_valid(egress.get("path")):
                return False
            if not _optional_position_valid(
                egress.get("destination_position")
            ):
                return False
    return True


def _has_executable_structure(payload: Mapping[str, Any]) -> bool:
    return any(
        bool(payload.get(name))
        for name in ("assignments", "task_records", "robot_schedules")
    )


def _mapping_rows(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _strict_mapping_rows(
    value: Any,
) -> list[Mapping[str, Any]] | None:
    if value is None:
        return []
    if not _is_sequence(value):
        return None
    if any(not isinstance(item, Mapping) for item in value):
        return None
    return list(value)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _optional_position_valid(value: Any) -> bool:
    return value is None or (
        isinstance(value, Mapping) and "x" in value and "y" in value
    )


def _path_container_valid(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, Mapping):
        nested_key = next(
            (key for key in ("path", "positions", "nodes") if key in value),
            None,
        )
        if nested_key is None:
            return "x" in value and "y" in value
        value = value.get(nested_key)
    if not _is_sequence(value):
        return False
    for step in value:
        if not isinstance(step, Mapping):
            return False
        position = step.get("position", step)
        if not isinstance(position, Mapping):
            return False
        if "x" not in position or "y" not in position:
            return False
    return True


def _path(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        nested = value.get("path", value.get("positions", value.get("nodes")))
        if nested is not None:
            value = nested
        elif "x" in value and "y" in value:
            return [
                {
                    "t": value.get(
                        "t",
                        value.get("time_step", value.get("time")),
                    ),
                    "position": _position(value),
                }
            ]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    result: list[dict[str, Any]] = []
    for step in value:
        if not isinstance(step, Mapping):
            continue
        position = step.get("position", step)
        result.append(
            {
                "t": step.get("t", step.get("time_step", step.get("time"))),
                "position": _position(position),
            }
        )
    return result


def _position(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    return {"x": value.get("x"), "y": value.get("y")}


def _hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
