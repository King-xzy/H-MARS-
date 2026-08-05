"""Energy risk analysis for H-MARS schedule plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from statistics import mean
from typing import Any, Iterable

from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    physically_achievable_battery,
    required_charging_steps,
)
from hmars.core.enums import ChargerStatus
from hmars.core.models import (
    Charger,
    ChargingAction,
    Robot,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
)


@dataclass(frozen=True)
class EnergyRiskSummary:
    """Aggregate energy risk summary for one schedule plan."""

    total_assignments: int
    feasible_assignment_count: int
    infeasible_assignment_count: int
    low_battery_robot_count: int
    critical_robot_count: int
    average_consumption: float
    max_consumption: float
    total_consumption: float
    risk_score: float
    high_risk_assignments: list[dict[str, Any]]
    robot_energy_details: list[dict[str, Any]]
    terminal_egress_count: int
    feasible_terminal_egress_count: int
    infeasible_terminal_egress_count: int
    terminal_egress_energy_consumption: float
    terminal_egress_energy_details: list[dict[str, Any]]


class EnergyRiskAnalyzer:
    """Analyze energy feasibility and post-task battery risks."""

    def __init__(self, battery_model: BatteryModel | None = None):
        """Create an energy risk analyzer."""

        self.battery_model = battery_model or BatteryModel()

    def analyze_plan(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
        chargers: Iterable[Charger] | None = None,
        warehouse_map: WarehouseMap | None = None,
    ) -> dict[str, Any]:
        """Analyze all assignments in a plan and return a structured summary."""

        authoritative_chargers = (
            tuple(chargers) if chargers is not None else None
        )
        robots_by_id = {robot.robot_id: robot for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        details: list[dict[str, Any]] = []
        terminal_egress_details: list[dict[str, Any]] = []
        warnings: list[str] = []
        schedules = {schedule.robot_id: schedule for schedule in plan.robot_schedules}
        charging_approach_infeasible_actions = [
            {
                "robot_id": schedule.robot_id,
                "action_index": action_index,
                "planned_start_time": int(action.planned_start_time),
                "planned_end_time": int(action.planned_end_time),
                "arrival_battery_before": round(float(action.battery_before), 4),
                "charging_position": (
                    action.charging_position.model_dump(mode="json")
                    if action.charging_position is not None
                    else None
                ),
            }
            for schedule in plan.robot_schedules
            for action_index, action in enumerate(schedule.charging_actions)
            if float(action.battery_before) < 0.0
        ]
        assignments_by_robot: dict[str, list[Any]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
        for robot_id, robot_assignments in assignments_by_robot.items():
            source_robot = robots_by_id.get(robot_id)
            if source_robot is None:
                warnings.append(f"missing_robot:{robot_id}")
                continue
            robot = deepcopy(source_robot)
            schedule = schedules.get(robot_id)
            pending_charging_actions = sorted(
                schedule.charging_actions if schedule is not None else [],
                key=lambda action: action.planned_end_time,
            )
            for assignment in sorted(
                robot_assignments,
                key=lambda item: (item.planned_start_time or 0, item.task_id),
            ):
                task = tasks_by_id.get(assignment.task_id)
                if task is None:
                    warnings.append(f"missing_task:{assignment.task_id}")
                    continue
                (
                    task_service_start,
                    task_service_start_source,
                    boundary_error,
                ) = _resolve_task_service_start(plan, assignment)
                if boundary_error is not None:
                    warnings.append(
                        "energy_service_start_unresolved:"
                        f"{assignment.task_id}:{boundary_error}"
                    )
                applied_actions = []
                applied_action_evidence: list[dict[str, Any]] = []
                blocked_anchored_actions = []
                remaining_actions = []
                for action in pending_charging_actions:
                    anchor_task_id = action.anchor_task_id
                    if (
                        anchor_task_id is not None
                        and anchor_task_id != assignment.task_id
                    ):
                        remaining_actions.append(action)
                        continue
                    if task_service_start is None:
                        if anchor_task_id is None:
                            remaining_actions.append(action)
                        else:
                            blocked_anchored_actions.append(action)
                        continue
                    if action.planned_end_time > task_service_start:
                        if anchor_task_id is None:
                            remaining_actions.append(action)
                        else:
                            blocked_anchored_actions.append(action)
                            warnings.append(
                                "energy_anchored_charge_after_service_start:"
                                f"{assignment.task_id}:"
                                f"{action.planned_end_time}>"
                                f"{task_service_start}"
                            )
                        continue
                    physics = _charging_physics_evidence(
                        action,
                        authoritative_chargers,
                        warehouse_map,
                    )
                    physics["observed_analysis_battery_before"] = round(
                        float(robot.battery),
                        4,
                    )
                    observed_before = float(robot.battery)
                    effective_before = min(
                        observed_before,
                        float(action.battery_before),
                    )
                    if (
                        not math.isfinite(observed_before)
                        or not 0.0 <= observed_before <= 100.0
                        or not math.isfinite(effective_before)
                        or not 0.0 <= effective_before <= 100.0
                    ):
                        # Reaching a charger with an invalid (most commonly
                        # negative) battery is an approach-energy failure, not
                        # permission to manufacture the declared target
                        # battery.  Keep the analyzer total and surface the
                        # failure to HardConstraintValidator instead of
                        # allowing the physical helper to raise through the
                        # scoring tool chain.
                        physics.update(
                            valid_for_energy_credit=False,
                            credited=False,
                            credited_target_reached=False,
                            effective_battery_before=round(
                                effective_before,
                                4,
                            ),
                            error_code="charging_approach_energy_infeasible",
                            validation_error="charging_before_out_of_range",
                            credit_source="none_fail_closed",
                        )
                        warning = (
                            "energy_charging_approach_infeasible:"
                            f"{robot_id}:{effective_before:.4f}"
                        )
                        warnings.append(warning)
                        approach_evidence = {
                            "robot_id": robot_id,
                            "action_index": next(
                                (
                                    index
                                    for index, candidate in enumerate(
                                        schedule.charging_actions
                                        if schedule is not None
                                        else []
                                    )
                                    if candidate is action
                                ),
                                None,
                            ),
                            "planned_start_time": int(
                                action.planned_start_time
                            ),
                            "planned_end_time": int(action.planned_end_time),
                            "arrival_battery_before": round(
                                effective_before,
                                4,
                            ),
                            "declared_battery_before": round(
                                float(action.battery_before),
                                4,
                            ),
                            "charging_position": (
                                action.charging_position.model_dump(mode="json")
                                if action.charging_position is not None
                                else None
                            ),
                            "reason": "charging_before_out_of_range",
                        }
                        if not any(
                            item.get("robot_id") == robot_id
                            and item.get("planned_start_time")
                            == approach_evidence["planned_start_time"]
                            and item.get("planned_end_time")
                            == approach_evidence["planned_end_time"]
                            for item in charging_approach_infeasible_actions
                        ):
                            charging_approach_infeasible_actions.append(
                                approach_evidence
                            )
                    elif physics["resolution_mode"] == "legacy_unverified":
                        # Compatibility only for direct callers that predate
                        # authoritative charger context.  Formal validation
                        # always supplies a registry and never relies on this
                        # unverified branch.
                        if float(action.battery_before) >= 0.0:
                            robot.battery = float(action.battery_after)
                            physics.update(
                                credited=True,
                                credited_target_reached=True,
                                credited_battery_after=round(
                                    float(robot.battery),
                                    4,
                                ),
                                credit_source=(
                                    "legacy_declared_target_unverified"
                                ),
                            )
                            applied_actions.append(action)
                        warnings.append(
                            "energy_charging_physics_unverified:"
                            f"{robot_id}:charging_registry_not_provided"
                        )
                    elif physics.get("valid_for_energy_credit"):
                        attainable = physically_achievable_battery(
                            observed_before,
                            action.battery_after,
                            physics["charging_rate"],
                            physics["planned_steps"],
                        )
                        robot.battery = attainable
                        physics.update(
                            credited=True,
                            credited_target_reached=(
                                attainable
                                >= float(action.battery_after) - 1e-6
                            ),
                            effective_battery_before=round(
                                effective_before,
                                4,
                            ),
                            credited_battery_after=round(attainable, 4),
                            credited_energy=round(
                                max(0.0, attainable - observed_before),
                                4,
                            ),
                            credit_source=PHYSICAL_CHARGING_POLICY,
                            target_shortfall=round(
                                max(
                                    0.0,
                                    float(action.battery_after) - attainable,
                                ),
                                4,
                            ),
                        )
                        applied_actions.append(action)
                    else:
                        warnings.append(
                            "energy_charging_physics_unverified:"
                            f"{robot_id}:"
                            f"{physics.get('error_code') or 'unknown'}"
                        )
                    if physics.get("credited"):
                        if action.charging_position is not None:
                            robot.position = deepcopy(
                                action.charging_position
                            )
                    applied_action_evidence.append(physics)
                pending_charging_actions = remaining_actions
                analysis_assignment = assignment
                if applied_actions:
                    analysis_assignment = _assignment_after_charge(
                        assignment,
                        max(action.planned_end_time for action in applied_actions),
                    )
                result = self.battery_model.estimate_consumption(
                    robot,
                    task,
                    analysis_assignment,
                )
                detail = asdict(result)
                detail["battery_before"] = round(robot.battery, 4)
                detail["applied_planned_charging_actions"] = len(applied_actions)
                detail["task_service_start_time"] = task_service_start
                detail["task_service_start_time_source"] = (
                    task_service_start_source
                )
                detail["charging_credit_blocked"] = (
                    task_service_start is None
                    or bool(blocked_anchored_actions)
                )
                detail["blocked_anchored_charging_actions"] = len(
                    blocked_anchored_actions
                )
                detail["charging_physics_evidence"] = (
                    applied_action_evidence
                )
                detail["sequence_index"] = len(details)
                detail["segment_type"] = "task_assignment"
                details.append(detail)
                robot.battery = result.remaining_battery
                robot.position = deepcopy(task.delivery_location)

            for action in pending_charging_actions:
                if action.anchor_task_id is not None:
                    warnings.append(
                        "energy_charging_anchor_unresolved:"
                        f"{robot_id}:{action.anchor_task_id}"
                    )

            terminal_egress = (
                schedule.terminal_egress
                if schedule is not None
                else None
            )
            if terminal_egress is not None:
                egress_detail = _terminal_egress_energy_detail(
                    self.battery_model,
                    robot,
                    terminal_egress,
                )
                egress_detail["sequence_index"] = len(details)
                terminal_egress_details.append(egress_detail)
                robot.battery = float(egress_detail["remaining_battery"])
                robot.position = deepcopy(
                    terminal_egress.destination_position
                )

        all_details = [*details, *terminal_egress_details]
        consumptions = [
            float(detail["total_consumption"]) for detail in all_details
        ]
        infeasible = [detail for detail in details if not detail["feasible"]]
        infeasible_egress = [
            detail
            for detail in terminal_egress_details
            if not detail["feasible"]
        ]
        all_infeasible = [*infeasible, *infeasible_egress]
        low = [detail for detail in all_details if detail["risk_level"] in {"low_battery", "critical", "infeasible"}]
        critical = [detail for detail in all_details if detail["risk_level"] in {"critical", "infeasible"}]
        high_risk = [detail for detail in all_details if detail["risk_level"] in {"low_battery", "critical", "infeasible"}]
        risk_score = (
            len(all_infeasible) * 5.0
            + len(critical) * 3.0
            + len(low) * 1.5
            + (mean(consumptions) / 20.0 if consumptions else 0.0)
        )
        summary = EnergyRiskSummary(
            total_assignments=len(plan.assignments),
            feasible_assignment_count=len(details) - len(infeasible),
            infeasible_assignment_count=len(infeasible),
            low_battery_robot_count=len({detail["robot_id"] for detail in low}),
            critical_robot_count=len({detail["robot_id"] for detail in critical}),
            average_consumption=round(mean(consumptions), 4) if consumptions else 0.0,
            max_consumption=max(consumptions) if consumptions else 0.0,
            total_consumption=round(sum(consumptions), 4),
            risk_score=round(risk_score, 4),
            high_risk_assignments=high_risk,
            robot_energy_details=all_details,
            terminal_egress_count=len(terminal_egress_details),
            feasible_terminal_egress_count=(
                len(terminal_egress_details) - len(infeasible_egress)
            ),
            infeasible_terminal_egress_count=len(infeasible_egress),
            terminal_egress_energy_consumption=round(
                sum(
                    float(detail["total_consumption"])
                    for detail in terminal_egress_details
                ),
                4,
            ),
            terminal_egress_energy_details=terminal_egress_details,
        )
        data = asdict(summary)
        data["normalized_risk_score"] = round(
            risk_score / max(risk_score + len(all_details), 1.0),
            4,
        )
        data["task_energy_details"] = details
        data["warnings"] = warnings
        data["charging_approach_infeasible_actions"] = (
            charging_approach_infeasible_actions
        )
        data["charging_physics_policy"] = PHYSICAL_CHARGING_POLICY
        data["charging_physics_registry_authoritative"] = (
            authoritative_chargers is not None
        )
        data["planning_energy_model"] = (
            self.battery_model.planning_model_provenance()
        )
        return data


def _charging_physics_evidence(
    action: ChargingAction,
    chargers: tuple[Charger, ...] | None,
    warehouse_map: WarehouseMap | None = None,
) -> dict[str, Any]:
    """Resolve one action to a physical charger and derive its contract."""

    location = (
        (
            int(action.charging_position.x),
            int(action.charging_position.y),
        )
        if action.charging_position is not None
        else None
    )
    evidence: dict[str, Any] = {
        "physics_policy": PHYSICAL_CHARGING_POLICY,
        "charger_id": action.charger_id,
        "charging_position": (
            {"x": location[0], "y": location[1]}
            if location is not None
            else None
        ),
        "declared_battery_before": float(action.battery_before),
        "declared_battery_after": float(action.battery_after),
        "planned_start_time": int(action.planned_start_time),
        "planned_end_time": int(action.planned_end_time),
        "planned_steps": max(
            0,
            int(action.planned_end_time)
            - int(action.planned_start_time),
        ),
        "credited": False,
        "valid_for_energy_credit": False,
    }
    if chargers is None:
        evidence.update(
            resolution_mode="legacy_unverified",
            physically_verified=False,
            error_code="charging_registry_not_provided",
        )
        return evidence
    if location is None:
        evidence.update(
            resolution_mode="unresolved",
            physically_verified=False,
            error_code="charging_position_missing",
        )
        return evidence

    if action.charger_id is not None:
        matches = [
            charger
            for charger in chargers
            if str(charger.charger_id) == str(action.charger_id)
        ]
        mode = "explicit_id"
        if not matches:
            error = "charging_resource_id_missing"
        elif len(matches) > 1:
            error = "charging_resource_duplicate_id"
        else:
            error = None
    else:
        matches = [
            charger
            for charger in chargers
            if (
                int(charger.position.x),
                int(charger.position.y),
            )
            == location
        ]
        mode = "legacy_unique_position"
        if not matches:
            error = "charging_resource_missing"
        elif len(matches) > 1:
            error = "charging_resource_identity_ambiguous"
        else:
            error = None
    evidence["resolution_mode"] = mode
    if error is not None:
        evidence.update(physically_verified=False, error_code=error)
        return evidence

    charger = matches[0]
    physical_location = (
        int(charger.position.x),
        int(charger.position.y),
    )
    evidence.update(
        resolved_charger_id=str(charger.charger_id),
        charger_status=str(charger.status),
        charging_rate=float(charger.charging_rate),
    )
    if physical_location != location:
        evidence.update(
            physically_verified=False,
            error_code="charging_resource_identity_mismatch",
        )
        return evidence
    if warehouse_map is not None and charger.position not in (
        warehouse_map.charging_zones
    ):
        evidence.update(
            physically_verified=False,
            error_code="charging_resource_not_registered_on_map",
        )
        return evidence
    if ChargerStatus(charger.status) != ChargerStatus.AVAILABLE:
        evidence.update(
            physically_verified=False,
            error_code="charging_resource_status_unavailable",
        )
        return evidence
    try:
        required_steps = required_charging_steps(
            action.battery_before,
            action.battery_after,
            charger.charging_rate,
        )
    except ValueError as exc:
        evidence.update(
            physically_verified=False,
            error_code=str(exc),
        )
        return evidence
    planned_steps = int(evidence["planned_steps"])
    if required_steps == 0:
        evidence.update(
            physically_verified=False,
            required_steps=0,
            error_code="charging_zero_gain",
        )
        return evidence
    evidence.update(
        physically_verified=True,
        valid_for_energy_credit=True,
        required_steps=required_steps,
        slack_steps=planned_steps - required_steps,
        duration_class=(
            "insufficient"
            if planned_steps < required_steps
            else "exact"
            if planned_steps == required_steps
            else "conservative_slack"
        ),
    )
    return evidence


def _resolve_task_service_start(
    plan: SchedulePlan,
    assignment: ScheduleAssignment,
) -> tuple[int | None, str, str | None]:
    """Resolve the pre-service boundary that makes a charge usable.

    MAPF's task-service mapping is authoritative whenever its key exists.  A
    damaged or incomplete modern mapping fails closed instead of borrowing a
    legacy time.  Only plans that entirely predate that mapping may fall back
    to assignment start, then to the earliest path sample.  Assignment end is
    intentionally never a source because a charge completed during service
    cannot retroactively power that task.
    """

    metrics = plan.metrics if isinstance(plan.metrics, dict) else {}
    if "task_service_start_times" in metrics:
        payload = metrics.get("task_service_start_times")
        if not isinstance(payload, dict):
            return None, "modern_metric_invalid", "mapping_not_dict"
        if assignment.task_id not in payload:
            return None, "modern_metric_missing_task", "task_missing"
        value = payload.get(assignment.task_id)
        if not _valid_nonnegative_int(value):
            return None, "modern_metric_invalid", "task_value_invalid"
        boundary = int(value)
        if (
            assignment.planned_start_time is not None
            and boundary < int(assignment.planned_start_time)
        ):
            return None, "modern_metric_invalid", "before_assignment_start"
        if (
            assignment.planned_end_time is not None
            and boundary > int(assignment.planned_end_time)
        ):
            return None, "modern_metric_invalid", "after_assignment_end"
        return boundary, "authoritative_mapf_metric", None

    if _valid_nonnegative_int(assignment.planned_start_time):
        return (
            int(assignment.planned_start_time),
            "legacy_assignment_start",
            None,
        )
    if assignment.planned_start_time is not None:
        return None, "legacy_boundary_unavailable", "assignment_start_invalid"

    path_steps = (
        list(assignment.path.path)
        if assignment.path is not None
        else []
    )
    path_times = [
        int(step.t)
        for step in path_steps
        if _valid_nonnegative_int(step.t)
    ]
    if path_times:
        return min(path_times), "legacy_path_earliest", None
    return None, "legacy_boundary_unavailable", "no_start_or_path"


def _valid_nonnegative_int(value: Any) -> bool:
    """Reject booleans, coercible strings, and non-integral timing values."""

    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _terminal_egress_energy_detail(
    battery_model: BatteryModel,
    robot: Robot,
    terminal_egress: Any,
) -> dict[str, Any]:
    """Recompute zero-payload energy for the post-delivery parking suffix."""

    runtime_replanned = bool(
        isinstance(terminal_egress.provenance, dict)
        and terminal_egress.provenance.get("runtime_replanned")
    )
    path_steps = list(terminal_egress.path.path)
    previous_position = (
        deepcopy(path_steps[0].position)
        if runtime_replanned and path_steps
        else deepcopy(robot.position)
    )
    previous_direction: tuple[int, int] | None = None
    movement_edges = 0
    turns = 0
    for step in path_steps[1:] if runtime_replanned else path_steps:
        direction = (
            int(step.position.x) - int(previous_position.x),
            int(step.position.y) - int(previous_position.y),
        )
        edge_distance = abs(direction[0]) + abs(direction[1])
        movement_edges += edge_distance
        if direction != (0, 0):
            if (
                previous_direction is not None
                and direction != previous_direction
            ):
                turns += 1
            previous_direction = direction
        previous_position = step.position

    base_consumption = movement_edges * battery_model.base_rate
    payload_consumption = 0.0
    turn_penalty = turns * battery_model.turn_rate
    congestion_penalty = (
        movement_edges
        * float(terminal_egress.path.congestion_risk)
        * battery_model.congestion_rate
    )
    total = round(
        base_consumption
        + payload_consumption
        + turn_penalty
        + congestion_penalty,
        4,
    )
    remaining = round(float(robot.battery) - total, 4)
    feasible = remaining >= battery_model.reserve_battery
    risk_level = (
        "infeasible"
        if not feasible
        else battery_model.classify_battery_risk(remaining)
    )
    return {
        "robot_id": robot.robot_id,
        # Retaining the task reference keeps old violation/report consumers
        # useful while ``segment_type`` makes the quality boundary explicit.
        "task_id": terminal_egress.after_task_id,
        "after_task_id": terminal_egress.after_task_id,
        "egress_id": terminal_egress.egress_id,
        "segment_type": "terminal_egress",
        "path_distance": round(float(movement_edges), 4),
        "payload": 0.0,
        "base_consumption": round(base_consumption, 4),
        "payload_consumption": 0.0,
        "turn_penalty": round(turn_penalty, 4),
        "congestion_penalty": round(congestion_penalty, 4),
        "total_consumption": total,
        "battery_before": round(float(robot.battery), 4),
        "remaining_battery": remaining,
        "feasible": feasible,
        "risk_level": risk_level,
        "expected_movement_edges": int(
            terminal_egress.expected_movement_edges
        ),
        "declared_expected_energy_consumption": round(
            float(terminal_egress.expected_energy_consumption),
            4,
        ),
        "reason": (
            f"Robot {robot.robot_id} consumes {total:.2f}% with zero payload "
            f"to reach terminal parking; remaining battery "
            f"{remaining:.2f}% classified as {risk_level}."
        ),
    }


def _assignment_after_charge(
    assignment: ScheduleAssignment,
    charge_end_time: int,
) -> ScheduleAssignment:
    """Return the task-execution suffix after an embedded charging prefix."""

    if assignment.path is None:
        return assignment
    suffix = [
        deepcopy(step)
        for step in assignment.path.path
        if int(step.t) >= int(charge_end_time)
    ]
    if not suffix:
        return assignment
    distance = sum(
        abs(int(current.position.x) - int(previous.position.x))
        + abs(int(current.position.y) - int(previous.position.y))
        for previous, current in zip(suffix, suffix[1:])
    )
    return assignment.model_copy(
        update={
            "path": RobotPath(
                robot_id=assignment.robot_id,
                path=suffix,
                distance=float(distance),
                estimated_time=max(0, suffix[-1].t - suffix[0].t),
                congestion_risk=assignment.path.congestion_risk,
            )
        },
        deep=True,
    )
