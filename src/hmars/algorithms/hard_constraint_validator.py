"""Deterministic hard-constraint validation from executable plan evidence.

The validator recomputes feasibility from the plan and its full planning
context. Cached upstream metrics remain supplementary evidence only; they are
never enough to mark a plan feasible.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    required_charging_steps,
)
from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.algorithms.execution_energy_ledger import (
    ExecutionEnergyLedger,
    ExecutionEnergyLedgerConfig,
)
from hmars.core.enums import ChargerStatus
from hmars.core.resource_capacity import (
    physical_charger_capacity_for,
    resource_capacity_map,
)
from hmars.core.models import (
    Charger,
    Robot,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
    WarehouseState,
)


@dataclass(frozen=True)
class HardViolation:
    """One execution-blocking schedule defect with machine-readable evidence."""

    code: str
    message: str
    task_id: str | None = None
    robot_ids: tuple[str, ...] = ()
    evidence: dict[str, Any] | None = None


@dataclass(frozen=True)
class HardConstraintResult:
    """Feasibility result consumed before soft-score ranking."""

    plan_id: str
    feasible: bool
    hard_violations: tuple[HardViolation, ...]
    checked_constraints: tuple[str, ...]
    charging_physics_evidence: tuple[dict[str, Any], ...] = ()
    execution_energy_evidence: dict[str, Any] | None = None


@dataclass(frozen=True)
class _ValidationContext:
    tasks: tuple[Task, ...]
    robots: tuple[Robot, ...]
    warehouse_map: WarehouseMap | None
    chargers: tuple[Charger, ...]
    missing_fields: tuple[str, ...]
    energy_parameters: dict[str, Any]
    energy_parameter_error: str | None = None


class HardConstraintValidator:
    """Recompute coverage, time-space, capacity, energy, and critical rules."""

    checked_constraints = (
        "validation_context_complete",
        "unique_context_robot_identity",
        "valid_initial_robot_battery_state",
        "complete_task_coverage",
        "unique_task_assignment",
        "robot_calendar_nonoverlap",
        "robot_lifecycle_continuity",
        "terminal_egress_contract_valid",
        "path_continuity",
        "collision_free",
        "edge_swap_free",
        "narrow_aisle_group_capacity_feasible",
        "all_tasks_reachable",
        "valid_energy_parameters",
        "energy_feasible",
        "no_severe_rule_violation",
        "physical_charging_resource_feasible",
        "resource_capacity_feasible",
    )

    def validate(
        self,
        plan: SchedulePlan,
        context: dict[str, Any] | None = None,
    ) -> HardConstraintResult:
        """Return fail-closed feasibility based on independently derived facts."""

        resolved = _resolve_context(context)
        violations: list[HardViolation] = []
        if resolved.missing_fields:
            violations.append(
                HardViolation(
                    code="validation_context_incomplete",
                    message=(
                        "Hard validation requires the full task, robot, map, and "
                        "charger context."
                    ),
                    evidence={"missing_fields": list(resolved.missing_fields)},
                )
            )

        tasks_by_id = {item.task_id: item for item in resolved.tasks}
        robots_by_id = {item.robot_id: item for item in resolved.robots}
        expected_task_ids = set(tasks_by_id)
        assignment_counts = Counter(
            assignment.task_id for assignment in plan.assignments
        )
        assigned_task_ids = set(assignment_counts)
        has_terminal_egress = any(
            schedule.terminal_egress is not None
            for schedule in plan.robot_schedules
        )
        terminal_egress_contract_required = bool(
            plan.metrics.get("terminal_egress_contract_version")
            or plan.metrics.get("terminal_egress_required")
            or has_terminal_egress
        )

        duplicate_schedule_robot_ids = sorted(
            robot_id
            for robot_id, count in Counter(
                schedule.robot_id for schedule in plan.robot_schedules
            ).items()
            if count > 1
        )
        for robot_id in duplicate_schedule_robot_ids:
            violations.append(
                HardViolation(
                    code="duplicate_robot_schedule",
                    robot_ids=(robot_id,),
                    message=(
                        "A plan must contain at most one RobotTaskSequence "
                        "for each robot."
                    ),
                    evidence={
                        "robot_id": robot_id,
                        "schedule_count": sum(
                            schedule.robot_id == robot_id
                            for schedule in plan.robot_schedules
                        ),
                    },
                )
            )

        duplicate_context_tasks = sorted(
            task_id
            for task_id, count in Counter(
                item.task_id for item in resolved.tasks
            ).items()
            if count > 1
        )
        if duplicate_context_tasks:
            violations.append(
                HardViolation(
                    code="duplicate_context_task",
                    message="The authoritative task context contains duplicate task IDs.",
                    evidence={"task_ids": duplicate_context_tasks},
                )
            )
        duplicate_context_robots = sorted(
            robot_id
            for robot_id, count in Counter(
                item.robot_id for item in resolved.robots
            ).items()
            if count > 1
        )
        if duplicate_context_robots:
            violations.append(
                HardViolation(
                    code="duplicate_context_robot",
                    message=(
                        "The authoritative robot context contains duplicate "
                        "robot IDs."
                    ),
                    robot_ids=tuple(duplicate_context_robots),
                    evidence={"robot_ids": duplicate_context_robots},
                )
            )
        for robot in resolved.robots:
            battery = float(robot.battery)
            if math.isfinite(battery) and 0.0 <= battery <= 100.0:
                continue
            violations.append(
                HardViolation(
                    code="robot_battery_state_invalid",
                    robot_ids=(robot.robot_id,),
                    message=(
                        "Initial robot battery must be finite and within "
                        "the physical range [0, 100]."
                    ),
                    evidence={
                        "robot_id": robot.robot_id,
                        "observed_battery": battery if math.isfinite(battery) else None,
                        "observed_battery_repr": repr(battery),
                        "minimum_battery": 0.0,
                        "maximum_battery": 100.0,
                    },
                )
            )
        for task_id in sorted(expected_task_ids - assigned_task_ids):
            violations.append(
                HardViolation(
                    code="unreachable_or_unassigned_task",
                    task_id=task_id,
                    message=f"Task {task_id} is not covered by the executable plan.",
                )
            )
        for task_id in sorted(assigned_task_ids - expected_task_ids):
            violations.append(
                HardViolation(
                    code="unknown_task_assignment",
                    task_id=task_id,
                    message=f"Assignment references task {task_id} outside the context.",
                )
            )
        for task_id, count in sorted(assignment_counts.items()):
            if count > 1:
                violations.append(
                    HardViolation(
                        code="duplicate_task_assignment",
                        task_id=task_id,
                        message=f"Task {task_id} is assigned {count} times.",
                        evidence={"assignment_count": count},
                    )
                )

        self._validate_assignment_structure(
            plan.assignments,
            tasks_by_id,
            robots_by_id,
            (
                plan.metrics.get("task_service_end_times", {})
                if isinstance(plan.metrics, dict)
                else {}
            ),
            violations,
            terminal_egress_contract_required,
        )
        self._validate_robot_calendars(plan.assignments, violations)
        self._validate_robot_lifecycle_continuity(
            plan.assignments,
            robots_by_id,
            violations,
        )
        self._validate_terminal_egress_contract(
            plan,
            violations,
            required=terminal_egress_contract_required,
        )
        charging_physics_evidence = self._validate_charging_contracts(
            plan,
            resolved.chargers,
            violations,
            resolved.warehouse_map,
        )
        self._validate_time_space_and_capacity(
            plan,
            resolved.warehouse_map,
            resolved.chargers,
            violations,
        )
        self._validate_narrow_aisle_group_capacity(
            plan,
            resolved.warehouse_map,
            violations,
        )
        execution_energy_evidence = self._validate_energy(
            plan,
            resolved,
            violations,
        )
        self._validate_critical_rules(plan, violations)

        return HardConstraintResult(
            plan_id=plan.plan_id,
            feasible=not violations,
            hard_violations=tuple(violations),
            checked_constraints=self.checked_constraints,
            charging_physics_evidence=tuple(charging_physics_evidence),
            execution_energy_evidence=execution_energy_evidence,
        )

    @staticmethod
    def _validate_assignment_structure(
        assignments: Iterable[ScheduleAssignment],
        tasks_by_id: Mapping[str, Task],
        robots_by_id: Mapping[str, Robot],
        task_service_end_times: Mapping[str, Any],
        violations: list[HardViolation],
        terminal_egress_contract_required: bool = False,
    ) -> None:
        for assignment in assignments:
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None:
                violations.append(
                    HardViolation(
                        code="unknown_robot_assignment",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id,),
                        message=(
                            f"Task {assignment.task_id} references unknown robot "
                            f"{assignment.robot_id}."
                        ),
                    )
                )
            if assignment.path is None or not assignment.path.path:
                violations.append(
                    HardViolation(
                        code="unreachable_task",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id,),
                        message=f"Task {assignment.task_id} has no executable route.",
                    )
                )
                continue
            if assignment.path.robot_id != assignment.robot_id:
                violations.append(
                    HardViolation(
                        code="path_robot_mismatch",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id, assignment.path.robot_id),
                        message="Assignment and path refer to different robots.",
                    )
                )
            steps = assignment.path.path
            if (
                assignment.planned_start_time is None
                or assignment.planned_end_time is None
                or assignment.planned_start_time > assignment.planned_end_time
            ):
                violations.append(
                    HardViolation(
                        code="invalid_assignment_interval",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id,),
                        message="Assignment has a missing or inverted time interval.",
                        evidence={
                            "planned_start_time": assignment.planned_start_time,
                            "planned_end_time": assignment.planned_end_time,
                        },
                    )
                )
            elif (
                steps[0].t != assignment.planned_start_time
                or steps[-1].t != assignment.planned_end_time
            ):
                violations.append(
                    HardViolation(
                        code="path_interval_mismatch",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id,),
                        message="Path endpoints do not match the assignment interval.",
                        evidence={
                            "path_start": steps[0].t,
                            "path_end": steps[-1].t,
                            "planned_start": assignment.planned_start_time,
                            "planned_end": assignment.planned_end_time,
                        },
                    )
                )
            for previous, current in zip(steps, steps[1:]):
                distance = abs(current.position.x - previous.position.x) + abs(
                    current.position.y - previous.position.y
                )
                if current.t != previous.t + 1 or distance > 1:
                    violations.append(
                        HardViolation(
                            code="path_discontinuity",
                            task_id=assignment.task_id,
                            robot_ids=(assignment.robot_id,),
                            message="Path contains a non-adjacent time-space transition.",
                            evidence={
                                "from": _step_dict(previous),
                                "to": _step_dict(current),
                                "manhattan_distance": distance,
                            },
                        )
                    )
                    break
            if robot is not None and task is not None:
                service_end_raw = task_service_end_times.get(
                    assignment.task_id,
                    assignment.planned_end_time,
                )
                try:
                    service_end = int(service_end_raw)
                except (TypeError, ValueError):
                    service_end = None
                if terminal_egress_contract_required and (
                    service_end != assignment.planned_end_time
                    or steps[-1].position != task.delivery_location
                ):
                    violations.append(
                        HardViolation(
                            code="task_path_extends_beyond_delivery",
                            task_id=task.task_id,
                            robot_ids=(robot.robot_id,),
                            message=(
                                "Under terminal-egress semantics, the task "
                                "assignment must end at delivery; post-service "
                                "motion belongs to TerminalEgressPlan."
                            ),
                            evidence={
                                "task_service_end_time": service_end,
                                "assignment_end_time": (
                                    assignment.planned_end_time
                                ),
                                "path_end_position": (
                                    steps[-1].position.model_dump(mode="json")
                                ),
                                "delivery_location": (
                                    task.delivery_location.model_dump(mode="json")
                                ),
                            },
                        )
                    )
                pickup_seen = any(
                    step.position == task.pickup_location
                    and (service_end is None or int(step.t) <= service_end)
                    for step in steps
                )
                service_step = next(
                    (
                        step
                        for step in steps
                        if service_end is not None and int(step.t) == service_end
                    ),
                    None,
                )
                if not pickup_seen:
                    violations.append(
                        HardViolation(
                            code="task_pickup_not_visited",
                            task_id=task.task_id,
                            robot_ids=(robot.robot_id,),
                            message="The executable route never visits the task pickup before service completion.",
                        )
                    )
                if (
                    service_step is None
                    or service_step.position != task.delivery_location
                ):
                    violations.append(
                        HardViolation(
                            code="task_service_endpoint_mismatch",
                            task_id=task.task_id,
                            robot_ids=(robot.robot_id,),
                            message="The declared task service completion is not at the delivery location.",
                            evidence={
                                "task_service_end_time": service_end,
                                "delivery_location": task.delivery_location.model_dump(mode="json"),
                                "observed_position": (
                                    service_step.position.model_dump(mode="json")
                                    if service_step is not None
                                    else None
                                ),
                            },
                        )
                    )
                if float(task.required_payload) > float(robot.max_payload):
                    violations.append(
                        HardViolation(
                            code="payload_capacity_exceeded",
                            task_id=task.task_id,
                            robot_ids=(robot.robot_id,),
                            message="Task payload exceeds the assigned robot capacity.",
                            evidence={
                                "required_payload": task.required_payload,
                                "max_payload": robot.max_payload,
                            },
                        )
                    )
                if str(robot.status).lower().rsplit(".", 1)[-1] in {
                    "fault",
                    "offline",
                }:
                    violations.append(
                        HardViolation(
                            code="faulted_robot_assignment",
                            task_id=task.task_id,
                            robot_ids=(robot.robot_id,),
                            message="A faulted or offline robot has an assignment.",
                        )
                    )

    @staticmethod
    def _validate_robot_calendars(
        assignments: Iterable[ScheduleAssignment],
        violations: list[HardViolation],
    ) -> None:
        by_robot: dict[str, list[ScheduleAssignment]] = defaultdict(list)
        for assignment in assignments:
            by_robot[assignment.robot_id].append(assignment)
        for robot_id, robot_assignments in sorted(by_robot.items()):
            ordered = sorted(
                robot_assignments,
                key=lambda item: (
                    item.planned_start_time
                    if item.planned_start_time is not None
                    else -1,
                    item.task_id,
                ),
            )
            for previous, current in zip(ordered, ordered[1:]):
                if (
                    previous.planned_end_time is not None
                    and current.planned_start_time is not None
                    and current.planned_start_time <= previous.planned_end_time
                ):
                    violations.append(
                        HardViolation(
                            code="robot_calendar_overlap",
                            robot_ids=(robot_id,),
                            message=f"Robot {robot_id} has overlapping assignments.",
                            evidence={
                                "first_task_id": previous.task_id,
                                "second_task_id": current.task_id,
                                "first_end": previous.planned_end_time,
                                "second_start": current.planned_start_time,
                            },
                        )
                    )

    @staticmethod
    def _validate_robot_lifecycle_continuity(
        assignments: Iterable[ScheduleAssignment],
        robots_by_id: Mapping[str, Robot],
        violations: list[HardViolation],
    ) -> None:
        """Validate the physical hand-off between a robot and its task paths."""

        by_robot: dict[str, list[ScheduleAssignment]] = defaultdict(list)
        for assignment in assignments:
            if assignment.path is not None and assignment.path.path:
                by_robot[assignment.robot_id].append(assignment)

        for robot_id, robot_assignments in sorted(by_robot.items()):
            ordered = sorted(
                robot_assignments,
                key=lambda item: (
                    item.planned_start_time
                    if item.planned_start_time is not None
                    else item.path.path[0].t,
                    item.task_id,
                ),
            )
            robot = robots_by_id.get(robot_id)
            first = ordered[0]
            first_position = first.path.path[0].position
            if robot is not None and first_position != robot.position:
                violations.append(
                    HardViolation(
                        code="initial_path_start_mismatch",
                        task_id=first.task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "The robot's first executable path does not start "
                            "at its authoritative initial position."
                        ),
                        evidence={
                            "robot_position": {
                                "x": robot.position.x,
                                "y": robot.position.y,
                            },
                            "path_start_position": {
                                "x": first_position.x,
                                "y": first_position.y,
                            },
                            "path_start_time": first.path.path[0].t,
                        },
                    )
                )

            for previous, current in zip(ordered, ordered[1:]):
                previous_position = previous.path.path[-1].position
                current_position = current.path.path[0].position
                if previous_position == current_position:
                    continue
                violations.append(
                    HardViolation(
                        code="inter_task_position_discontinuity",
                        task_id=current.task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Consecutive task paths do not share a physical "
                            "handoff position."
                        ),
                        evidence={
                            "previous_task_id": previous.task_id,
                            "current_task_id": current.task_id,
                            "previous_end": _step_dict(previous.path.path[-1]),
                            "current_start": _step_dict(current.path.path[0]),
                        },
                    )
                )

    @staticmethod
    def _validate_terminal_egress_contract(
        plan: SchedulePlan,
        violations: list[HardViolation],
        *,
        required: bool,
    ) -> None:
        """Validate the typed post-delivery suffix without redefining task time."""

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = defaultdict(list)
        assignments_by_task: dict[str, ScheduleAssignment] = {}
        for assignment in plan.assignments:
            assignments_by_robot[assignment.robot_id].append(assignment)
            assignments_by_task[assignment.task_id] = assignment

        schedules_by_robot = {
            schedule.robot_id: schedule for schedule in plan.robot_schedules
        }
        raw_required_ids = plan.metrics.get(
            "terminal_egress_required_robot_ids",
            [],
        )
        required_ids = (
            {str(robot_id) for robot_id in raw_required_ids}
            if isinstance(raw_required_ids, list)
            else set()
        )
        if required and not required_ids:
            required_ids = set(assignments_by_robot)

        for robot_id in sorted(required_ids):
            schedule = schedules_by_robot.get(robot_id)
            if schedule is None or schedule.terminal_egress is None:
                violations.append(
                    HardViolation(
                        code="terminal_egress_missing",
                        robot_ids=(robot_id,),
                        message=(
                            "The terminal-egress contract requires an explicit "
                            "parking suffix for every robot with assignments."
                        ),
                    )
                )

        seen_robots: set[str] = set()
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is None:
                continue
            robot_id = schedule.robot_id
            if robot_id in seen_robots:
                violations.append(
                    HardViolation(
                        code="duplicate_terminal_egress",
                        robot_ids=(robot_id,),
                        message="A robot has more than one terminal-egress record.",
                    )
                )
            seen_robots.add(robot_id)
            if egress.robot_id != robot_id or egress.path.robot_id != robot_id:
                violations.append(
                    HardViolation(
                        code="terminal_egress_robot_mismatch",
                        robot_ids=tuple(
                            sorted(
                                {
                                    robot_id,
                                    egress.robot_id,
                                    egress.path.robot_id,
                                }
                            )
                        ),
                        message=(
                            "Robot schedule, terminal egress, and egress path "
                            "must identify the same robot."
                        ),
                    )
                )

            robot_assignments = assignments_by_robot.get(robot_id, [])
            final_assignment = max(
                robot_assignments,
                key=lambda item: (
                    item.planned_end_time
                    if item.planned_end_time is not None
                    else -1,
                    item.task_id,
                ),
                default=None,
            )
            referenced_assignment = assignments_by_task.get(
                egress.after_task_id
            )
            if (
                referenced_assignment is None
                or referenced_assignment.robot_id != robot_id
                or final_assignment is None
                or final_assignment.task_id != egress.after_task_id
            ):
                violations.append(
                    HardViolation(
                        code="terminal_egress_not_after_final_task",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Terminal egress must reference the robot's final "
                            "task assignment."
                        ),
                        evidence={
                            "declared_after_task_id": egress.after_task_id,
                            "actual_final_task_id": (
                                final_assignment.task_id
                                if final_assignment is not None
                                else None
                            ),
                        },
                    )
                )
                continue

            if (
                referenced_assignment.path is None
                or not referenced_assignment.path.path
                or referenced_assignment.planned_end_time is None
            ):
                violations.append(
                    HardViolation(
                        code="terminal_egress_origin_missing",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Terminal egress has no executable task-delivery "
                            "origin."
                        ),
                    )
                )
                continue

            steps = egress.path.path
            expected_start = int(referenced_assignment.planned_end_time) + 1
            if not steps:
                violations.append(
                    HardViolation(
                        code="terminal_egress_path_missing",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message="Terminal egress has no executable path samples.",
                    )
                )
                continue
            runtime_replanned = bool(
                isinstance(egress.provenance, Mapping)
                and egress.provenance.get("runtime_replanned")
            )
            declared_start_is_valid = (
                int(egress.planned_start_time) >= expected_start
                if runtime_replanned
                else int(egress.planned_start_time) == expected_start
            )
            if (
                not declared_start_is_valid
                or int(steps[0].t) != int(egress.planned_start_time)
            ):
                violations.append(
                    HardViolation(
                        code="terminal_egress_start_mismatch",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Terminal egress must begin exactly one tick after "
                            "task delivery."
                        ),
                        evidence={
                            "task_end_time": referenced_assignment.planned_end_time,
                            "expected_start_time": expected_start,
                            "declared_start_time": egress.planned_start_time,
                            "path_start_time": steps[0].t,
                            "runtime_replanned": runtime_replanned,
                        },
                    )
                )
            if (
                int(egress.planned_end_time) != int(steps[-1].t)
                or int(egress.planned_end_time)
                < int(egress.planned_start_time)
            ):
                violations.append(
                    HardViolation(
                        code="terminal_egress_interval_mismatch",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message="Terminal egress path and declared interval disagree.",
                        evidence={
                            "declared_start_time": egress.planned_start_time,
                            "declared_end_time": egress.planned_end_time,
                            "path_start_time": steps[0].t,
                            "path_end_time": steps[-1].t,
                        },
                    )
                )

            previous = (
                steps[0]
                if runtime_replanned
                else referenced_assignment.path.path[-1]
            )
            movement_edges = 0
            discontinuity: dict[str, Any] | None = None
            path_suffix = steps[1:] if runtime_replanned else steps
            for current in path_suffix:
                distance = abs(current.position.x - previous.position.x) + abs(
                    current.position.y - previous.position.y
                )
                movement_edges += distance
                if current.t != previous.t + 1 or distance > 1:
                    discontinuity = {
                        "from": _step_dict(previous),
                        "to": _step_dict(current),
                        "manhattan_distance": distance,
                    }
                    break
                previous = current
            if discontinuity is not None:
                violations.append(
                    HardViolation(
                        code="terminal_egress_path_discontinuity",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Terminal egress contains a non-adjacent "
                            "time-space transition."
                        ),
                        evidence=discontinuity,
                    )
                )
            elif movement_edges != int(egress.expected_movement_edges):
                violations.append(
                    HardViolation(
                        code="terminal_egress_distance_mismatch",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Declared terminal movement edges do not match the "
                            "physical suffix."
                        ),
                        evidence={
                            "declared_movement_edges": (
                                egress.expected_movement_edges
                            ),
                            "observed_movement_edges": movement_edges,
                        },
                    )
                )

            if steps[-1].position != egress.destination_position:
                violations.append(
                    HardViolation(
                        code="terminal_egress_destination_mismatch",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message="Terminal egress does not end at its parking bay.",
                        evidence={
                            "path_end_position": (
                                steps[-1].position.model_dump(mode="json")
                            ),
                            "destination_position": (
                                egress.destination_position.model_dump(mode="json")
                            ),
                        },
                    )
                )
            if (
                egress.hold_until is None
                or int(egress.hold_until) < int(egress.planned_end_time)
            ):
                violations.append(
                    HardViolation(
                        code="terminal_parking_hold_missing",
                        task_id=egress.after_task_id,
                        robot_ids=(robot_id,),
                        message=(
                            "Terminal parking must remain reserved through an "
                            "explicit finite validation horizon."
                        ),
                        evidence={
                            "planned_end_time": egress.planned_end_time,
                            "hold_until": egress.hold_until,
                        },
                    )
                )

    @staticmethod
    def _validate_charging_contracts(
        plan: SchedulePlan,
        chargers: Iterable[Charger],
        violations: list[HardViolation],
        warehouse_map: WarehouseMap | None = None,
    ) -> list[dict[str, Any]]:
        """Require every declared charge to occur on a physical charger."""

        physical_chargers = tuple(chargers)
        registered_map_zones = (
            {
                (int(position.x), int(position.y))
                for position in warehouse_map.charging_zones
            }
            if warehouse_map is not None
            else None
        )
        physics_evidence: list[dict[str, Any]] = []
        duplicate_charger_ids = sorted(
            charger_id
            for charger_id, count in Counter(
                str(charger.charger_id)
                for charger in physical_chargers
            ).items()
            if count > 1
        )
        for charger_id in duplicate_charger_ids:
            violations.append(
                HardViolation(
                    code="charging_resource_duplicate_id",
                    message=(
                        "The authoritative physical charger registry contains "
                        "a duplicate charger ID."
                    ),
                    evidence={"charger_id": charger_id},
                )
            )
        chargers_by_id = {
            str(charger.charger_id): charger
            for charger in physical_chargers
        }
        charger_positions = {
            (int(charger.position.x), int(charger.position.y))
            for charger in physical_chargers
        }
        path_positions: dict[str, dict[int, set[tuple[int, int]]]] = (
            defaultdict(lambda: defaultdict(set))
        )
        charger_id_occupancy: dict[
            tuple[str, int],
            list[tuple[str, int]],
        ] = defaultdict(list)
        charger_id_capacities: dict[str, int] = {}
        for assignment in plan.assignments:
            if assignment.path is None:
                continue
            for step in assignment.path.path:
                path_positions[assignment.robot_id][int(step.t)].add(
                    (int(step.position.x), int(step.position.y))
                )

        for schedule in plan.robot_schedules:
            ordered_actions = sorted(
                schedule.charging_actions,
                key=lambda item: (
                    int(item.planned_start_time),
                    int(item.planned_end_time),
                    str(item.charger_id or ""),
                ),
            )
            for previous, current in zip(
                ordered_actions,
                ordered_actions[1:],
            ):
                if int(current.planned_start_time) < int(
                    previous.planned_end_time
                ):
                    violations.append(
                        HardViolation(
                            code="charging_action_overlap",
                            robot_ids=(schedule.robot_id,),
                            message=(
                                "One robot cannot receive energy from "
                                "overlapping charging actions."
                            ),
                            evidence={
                                "first_interval": [
                                    int(previous.planned_start_time),
                                    int(previous.planned_end_time),
                                ],
                                "second_interval": [
                                    int(current.planned_start_time),
                                    int(current.planned_end_time),
                                ],
                            },
                        )
                    )
            for action_index, action in enumerate(ordered_actions):
                start_time = int(action.planned_start_time)
                end_time = int(action.planned_end_time)
                if end_time <= start_time:
                    violations.append(
                        HardViolation(
                            code="invalid_charging_interval",
                            robot_ids=(schedule.robot_id,),
                            message=(
                                "Charging action must have a positive-duration "
                                "half-open interval."
                            ),
                            evidence={
                                "planned_start_time": start_time,
                                "planned_end_time": end_time,
                            },
                        )
                    )
                    physics_evidence.append(
                        {
                            "physics_policy": PHYSICAL_CHARGING_POLICY,
                            "robot_id": schedule.robot_id,
                            "charger_id": action.charger_id,
                            "planned_start_time": start_time,
                            "planned_end_time": end_time,
                            "planned_steps": end_time - start_time,
                            "duration_class": "invalid_interval",
                        }
                    )
                    continue

                if action.charging_position is None:
                    location: tuple[int, int] | None = None
                else:
                    location = (
                        int(action.charging_position.x),
                        int(action.charging_position.y),
                    )
                physical_charger: Charger | None = None
                resolution_mode = "unresolved"
                if action.charger_id is not None:
                    charger_id = str(action.charger_id)
                    matching_ids = [
                        charger
                        for charger in physical_chargers
                        if str(charger.charger_id) == charger_id
                    ]
                    resolution_mode = "explicit_id"
                    physical_charger = (
                        matching_ids[0]
                        if len(matching_ids) == 1
                        else None
                    )
                    if not matching_ids:
                        violations.append(
                            HardViolation(
                                code="charging_resource_id_missing",
                                robot_ids=(schedule.robot_id,),
                                message=(
                                    "Charging action references a charger ID "
                                    "that is absent from the authoritative "
                                    "physical resource registry."
                                ),
                                evidence={
                                    "charger_id": charger_id,
                                    "registered_charger_ids": sorted(
                                        chargers_by_id
                                    ),
                                },
                            )
                        )
                    elif len(matching_ids) > 1:
                        # The registry-level violation above owns the duplicate
                        # ID evidence; this action remains unresolved.
                        physical_charger = None
                    else:
                        physical_location = (
                            int(physical_charger.position.x),
                            int(physical_charger.position.y),
                        )
                        if location != physical_location:
                            violations.append(
                                HardViolation(
                                    code=(
                                        "charging_resource_identity_mismatch"
                                    ),
                                    robot_ids=(schedule.robot_id,),
                                    message=(
                                        "Charging action position does not "
                                        "match its declared physical charger."
                                    ),
                                    evidence={
                                        "charger_id": charger_id,
                                        "charging_position": (
                                            {
                                                "x": location[0],
                                                "y": location[1],
                                            }
                                            if location is not None
                                            else None
                                        ),
                                        "physical_charger_position": {
                                            "x": physical_location[0],
                                            "y": physical_location[1],
                                        },
                                    },
                                )
                            )
                elif location is not None:
                    matching_positions = [
                        charger
                        for charger in physical_chargers
                        if (
                            int(charger.position.x),
                            int(charger.position.y),
                        )
                        == location
                    ]
                    resolution_mode = "legacy_unique_position"
                    if len(matching_positions) == 1:
                        physical_charger = matching_positions[0]
                    elif len(matching_positions) > 1:
                        violations.append(
                            HardViolation(
                                code=(
                                    "charging_resource_identity_ambiguous"
                                ),
                                robot_ids=(schedule.robot_id,),
                                message=(
                                    "Legacy position-only charging is "
                                    "ambiguous because multiple physical "
                                    "chargers share the location."
                                ),
                                evidence={
                                    "charging_position": {
                                        "x": location[0],
                                        "y": location[1],
                                    },
                                    "matching_charger_ids": sorted(
                                        str(item.charger_id)
                                        for item in matching_positions
                                    ),
                                },
                            )
                        )
                if location not in charger_positions:
                    violations.append(
                        HardViolation(
                            code="charging_resource_missing",
                            robot_ids=(schedule.robot_id,),
                            message=(
                                "Charging action does not reference an "
                                "authoritative physical charger."
                            ),
                            evidence={
                                "charger_id": action.charger_id,
                                "charging_position": (
                                    {"x": location[0], "y": location[1]}
                                    if location is not None
                                    else None
                                ),
                                "physical_charger_positions": [
                                    {"x": x, "y": y}
                                    for x, y in sorted(charger_positions)
                                ],
                            },
                        )
                    )

                evidence: dict[str, Any] = {
                    "physics_policy": PHYSICAL_CHARGING_POLICY,
                    "robot_id": schedule.robot_id,
                    "charger_id": action.charger_id,
                    "resolved_charger_id": (
                        str(physical_charger.charger_id)
                        if physical_charger is not None
                        else None
                    ),
                    "resolution_mode": resolution_mode,
                    "planned_start_time": start_time,
                    "planned_end_time": end_time,
                    "planned_steps": end_time - start_time,
                    "declared_battery_before": float(
                        action.battery_before
                    ),
                    "declared_battery_after": float(action.battery_after),
                }
                if physical_charger is not None:
                    physical_location = (
                        int(physical_charger.position.x),
                        int(physical_charger.position.y),
                    )
                    registered_on_map = (
                        registered_map_zones is None
                        or physical_location in registered_map_zones
                    )
                    evidence.update(
                        charger_status=str(physical_charger.status),
                        charging_rate=float(
                            physical_charger.charging_rate
                        ),
                        registered_on_warehouse_map=registered_on_map,
                    )
                    if not registered_on_map:
                        violations.append(
                            HardViolation(
                                code=(
                                    "charging_resource_not_registered_on_map"
                                ),
                                robot_ids=(schedule.robot_id,),
                                message=(
                                    "Physical charger is absent from the "
                                    "warehouse map charging zones."
                                ),
                                evidence={
                                    "charger_id": (
                                        physical_charger.charger_id
                                    ),
                                    "charging_position": {
                                        "x": physical_location[0],
                                        "y": physical_location[1],
                                    },
                                },
                            )
                        )
                    else:
                        resolved_charger_id = str(
                            physical_charger.charger_id
                        )
                        charger_id_capacities[resolved_charger_id] = (
                            physical_charger_capacity_for(
                                (
                                    warehouse_map.metadata
                                    if warehouse_map is not None
                                    else {}
                                ),
                                physical_location,
                                1,
                            )
                        )
                        for time_step in range(start_time, end_time):
                            charger_id_occupancy[
                                (resolved_charger_id, time_step)
                            ].append((schedule.robot_id, action_index))
                    if (
                        ChargerStatus(physical_charger.status)
                        != ChargerStatus.AVAILABLE
                    ):
                        violations.append(
                            HardViolation(
                                code=(
                                    "charging_resource_status_unavailable"
                                ),
                                robot_ids=(schedule.robot_id,),
                                message=(
                                    "Charging action references a physical "
                                    "charger that is not available."
                                ),
                                evidence={
                                    "charger_id": (
                                        physical_charger.charger_id
                                    ),
                                    "charger_status": str(
                                        physical_charger.status
                                    ),
                                    "occupied_by": (
                                        physical_charger.occupied_by
                                    ),
                                },
                            )
                        )
                        evidence["duration_class"] = (
                            "resource_unavailable"
                        )
                    else:
                        try:
                            required_steps = required_charging_steps(
                                action.battery_before,
                                action.battery_after,
                                physical_charger.charging_rate,
                            )
                        except ValueError as exc:
                            code = str(exc)
                            violations.append(
                                HardViolation(
                                    code=code,
                                    robot_ids=(schedule.robot_id,),
                                    message=(
                                        "Charging action has an invalid "
                                        "physical energy contract."
                                    ),
                                    evidence={
                                        **evidence,
                                        "error_code": code,
                                    },
                                )
                            )
                            evidence.update(
                                duration_class="invalid_energy_contract",
                                error_code=code,
                            )
                        else:
                            evidence["required_steps"] = required_steps
                            if required_steps == 0:
                                violations.append(
                                    HardViolation(
                                        code="charging_zero_gain",
                                        robot_ids=(schedule.robot_id,),
                                        message=(
                                            "A charging action must declare "
                                            "a positive battery gain."
                                        ),
                                        evidence=dict(evidence),
                                    )
                                )
                                evidence["duration_class"] = "zero_gain"
                            elif end_time - start_time < required_steps:
                                violations.append(
                                    HardViolation(
                                        code=(
                                            "charging_duration_insufficient"
                                        ),
                                        robot_ids=(schedule.robot_id,),
                                        message=(
                                            "The declared charging interval "
                                            "cannot physically deliver the "
                                            "target battery."
                                        ),
                                        evidence={
                                            **evidence,
                                            "required_steps": required_steps,
                                            "shortfall_steps": (
                                                required_steps
                                                - (end_time - start_time)
                                            ),
                                        },
                                    )
                                )
                                evidence.update(
                                    duration_class="insufficient",
                                    slack_steps=(
                                        end_time
                                        - start_time
                                        - required_steps
                                    ),
                                )
                            else:
                                slack = (
                                    end_time - start_time - required_steps
                                )
                                evidence.update(
                                    duration_class=(
                                        "exact"
                                        if slack == 0
                                        else "conservative_slack"
                                    ),
                                    slack_steps=slack,
                                )
                else:
                    evidence["duration_class"] = "resource_unresolved"
                physics_evidence.append(evidence)

                missing_times = [
                    time_step
                    for time_step in range(start_time, end_time)
                    if location is None
                    or path_positions[schedule.robot_id].get(time_step)
                    != {location}
                ]
                if missing_times:
                    violations.append(
                        HardViolation(
                            code="charging_path_not_preserved",
                            robot_ids=(schedule.robot_id,),
                            message=(
                                "The executable path does not keep the robot "
                                "at the declared charger for the full interval."
                            ),
                            evidence={
                                "charging_position": (
                                    {"x": location[0], "y": location[1]}
                                    if location is not None
                                    else None
                                ),
                                "planned_start_time": start_time,
                                "planned_end_time": end_time,
                                "first_missing_time": missing_times[0],
                                "missing_sample_count": len(missing_times),
                            },
                        )
                    )
        overloaded_samples: dict[
            str,
            list[tuple[int, tuple[tuple[str, int], ...]]],
        ] = defaultdict(list)
        for (charger_id, time_step), bindings in sorted(
            charger_id_occupancy.items()
        ):
            capacity = charger_id_capacities.get(charger_id, 1)
            stable_bindings = tuple(sorted(bindings))
            if len(stable_bindings) > capacity:
                overloaded_samples[charger_id].append(
                    (time_step, stable_bindings)
                )
        for charger_id, samples in sorted(overloaded_samples.items()):
            for start_time, end_time, bindings in (
                _merge_charger_capacity_samples(samples)
            ):
                violations.append(
                    HardViolation(
                        code="charging_resource_id_capacity_conflict",
                        robot_ids=tuple(
                            sorted({robot_id for robot_id, _ in bindings})
                        ),
                        message=(
                            "Concurrent charging actions exceed the capacity "
                            "of one physical charger identity."
                        ),
                        evidence={
                            "charger_id": charger_id,
                            "start_time": start_time,
                            "end_time": end_time,
                            "capacity": charger_id_capacities.get(
                                charger_id,
                                1,
                            ),
                            "occupancy": len(bindings),
                            "action_bindings": [
                                {
                                    "robot_id": robot_id,
                                    "action_index": action_index,
                                }
                                for robot_id, action_index in bindings
                            ],
                        },
                    )
                )
        return physics_evidence

    @staticmethod
    def _validate_time_space_and_capacity(
        plan: SchedulePlan,
        warehouse_map: WarehouseMap | None,
        chargers: Iterable[Charger],
        violations: list[HardViolation],
    ) -> None:
        capacities = _resource_capacities(warehouse_map, chargers)
        vertices: dict[tuple[int, int, int], set[str]] = defaultdict(set)
        edges: dict[
            tuple[tuple[int, int], tuple[int, int], int],
            set[str],
        ] = defaultdict(set)
        for assignment in plan.assignments:
            if assignment.path is None:
                continue
            previous = None
            for step in assignment.path.path:
                position = (step.position.x, step.position.y)
                vertices[(position[0], position[1], step.t)].add(
                    assignment.robot_id
                )
                if previous is not None:
                    edges[(previous, position, step.t)].add(assignment.robot_id)
                previous = position
        assignments_by_task = {
            assignment.task_id: assignment for assignment in plan.assignments
        }
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is None:
                continue
            assignment = assignments_by_task.get(egress.after_task_id)
            previous = None
            runtime_replanned = bool(
                isinstance(egress.provenance, Mapping)
                and egress.provenance.get("runtime_replanned")
            )
            if (
                not runtime_replanned
                and assignment is not None
                and assignment.path is not None
                and assignment.path.path
            ):
                endpoint = assignment.path.path[-1].position
                previous = (endpoint.x, endpoint.y)
            for step in egress.path.path:
                position = (step.position.x, step.position.y)
                vertices[(position[0], position[1], step.t)].add(
                    schedule.robot_id
                )
                if previous is not None:
                    edges[(previous, position, step.t)].add(schedule.robot_id)
                previous = position
            if egress.path.path and egress.hold_until is not None:
                destination = egress.destination_position
                for time_step in range(
                    int(egress.planned_end_time) + 1,
                    int(egress.hold_until) + 1,
                ):
                    vertices[
                        (destination.x, destination.y, time_step)
                    ].add(schedule.robot_id)
        for schedule in plan.robot_schedules:
            for action in schedule.charging_actions:
                if action.charging_position is None:
                    continue
                if action.planned_end_time <= action.planned_start_time:
                    continue
                for time_step in range(
                    action.planned_start_time,
                    action.planned_end_time,
                ):
                    vertices[
                        (
                            action.charging_position.x,
                            action.charging_position.y,
                            time_step,
                        )
                    ].add(schedule.robot_id)

        for (x, y, time_step), robot_ids in sorted(vertices.items()):
            capacity = capacities.get((x, y), 1)
            if len(robot_ids) > capacity:
                violations.append(
                    HardViolation(
                        code=(
                            "resource_capacity_conflict"
                            if (x, y) in capacities
                            else "vertex_collision"
                        ),
                        robot_ids=tuple(sorted(robot_ids)),
                        message=(
                            f"{len(robot_ids)} robots occupy ({x}, {y}) at "
                            f"t={time_step}, exceeding capacity {capacity}."
                        ),
                        evidence={
                            "position": {"x": x, "y": y},
                            "time_step": time_step,
                            "capacity": capacity,
                            "occupancy": len(robot_ids),
                        },
                    )
                )
        seen_swaps: set[
            tuple[tuple[int, int], tuple[int, int], int, tuple[str, ...]]
        ] = set()
        for (source, target, time_step), robot_ids in sorted(edges.items()):
            if source == target:
                continue
            reverse_ids = edges.get((target, source, time_step), set())
            for left in robot_ids:
                for right in reverse_ids:
                    if left == right:
                        continue
                    endpoints = tuple(sorted((source, target)))
                    robots = tuple(sorted((left, right)))
                    key = (endpoints[0], endpoints[1], time_step, robots)
                    if key in seen_swaps:
                        continue
                    seen_swaps.add(key)
                    violations.append(
                        HardViolation(
                            code="edge_swap_collision",
                            robot_ids=robots,
                            message=f"Robots {robots} swap an edge at t={time_step}.",
                            evidence={
                                "from": {"x": source[0], "y": source[1]},
                                "to": {"x": target[0], "y": target[1]},
                                "time_step": time_step,
                            },
                        )
                    )

    @staticmethod
    def _validate_energy(
        plan: SchedulePlan,
        context: _ValidationContext,
        violations: list[HardViolation],
    ) -> None:
        if not context.tasks or not context.robots:
            return
        if context.energy_parameter_error is not None:
            violations.append(
                HardViolation(
                    code="energy_parameter_invalid",
                    message=(
                        "Explicit energy_parameters must be a mapping that "
                        "satisfies the physical planning-model contract."
                    ),
                    evidence={"reason": context.energy_parameter_error},
                )
            )
            return
        model_fields = {
            "base_rate",
            "payload_rate",
            "turn_rate",
            "congestion_rate",
            "low_battery_threshold",
            "safe_battery_threshold",
            "reserve_battery",
        }
        parameter_aliases = {
            "base_consumption_rate": "base_rate",
            "payload_consumption_rate": "payload_rate",
            "turn_consumption_rate": "turn_rate",
            "congestion_consumption_rate": "congestion_rate",
        }
        parameters: dict[str, Any] = {}
        for raw_key, value in context.energy_parameters.items():
            key = parameter_aliases.get(raw_key, raw_key)
            if key in model_fields:
                parameters[key] = value
        try:
            battery_model = BatteryModel(**parameters)
        except (TypeError, ValueError) as exc:
            violations.append(
                HardViolation(
                    code="energy_parameter_invalid",
                    message=(
                        "Energy feasibility parameters must satisfy the "
                        "finite physical planning-model contract."
                    ),
                    evidence={
                        "parameter_names": sorted(parameters),
                        "reason": str(exc),
                    },
                )
            )
            return
        analysis = EnergyRiskAnalyzer(battery_model).analyze_plan(
            plan,
            list(context.robots),
            list(context.tasks),
            list(context.chargers),
            context.warehouse_map,
        )
        charging_target_shortfalls = [
            {
                **evidence,
                "robot_id": str(
                    evidence.get("robot_id")
                    or detail.get("robot_id")
                    or ""
                ),
                "task_id": detail.get("task_id"),
            }
            for detail in analysis.get("robot_energy_details", [])
            for evidence in detail.get("charging_physics_evidence", [])
            if evidence.get("valid_for_energy_credit") is True
            and (
                evidence.get("credited_target_reached") is False
                or float(evidence.get("target_shortfall", 0.0) or 0.0)
                > 1e-6
            )
        ]
        if charging_target_shortfalls:
            violations.append(
                HardViolation(
                    code="charging_energy_target_shortfall",
                    message=(
                        "Observed arrival battery and the physical charger "
                        "window cannot deliver the declared target energy."
                    ),
                    robot_ids=tuple(
                        sorted(
                            {
                                item["robot_id"]
                                for item in charging_target_shortfalls
                                if item["robot_id"]
                            }
                        )
                    ),
                    evidence={"actions": charging_target_shortfalls},
                )
            )
        infeasible_charging_approaches = list(
            analysis.get("charging_approach_infeasible_actions", [])
        )
        if infeasible_charging_approaches:
            violations.append(
                HardViolation(
                    code="charging_approach_energy_infeasible",
                    message=(
                        "At least one robot is predicted to deplete before "
                        "reaching its planned charger."
                    ),
                    robot_ids=tuple(
                        sorted(
                            {
                                str(item.get("robot_id"))
                                for item in infeasible_charging_approaches
                            }
                        )
                    ),
                    evidence={
                        "actions": infeasible_charging_approaches,
                    },
                )
            )
        reference_warnings = [
            item
            for item in analysis.get("warnings", [])
            if not str(item).startswith(
                "energy_charging_physics_unverified:"
            )
        ]
        if reference_warnings:
            violations.append(
                HardViolation(
                    code="energy_context_reference_missing",
                    message="Energy recomputation could not resolve every assignment.",
                    evidence={"warnings": reference_warnings},
                )
            )
        infeasible_terminal_egress = [
            item
            for item in analysis.get("terminal_egress_energy_details", [])
            if item.get("feasible") is not True
        ]
        if infeasible_terminal_egress:
            violations.append(
                HardViolation(
                    code="terminal_egress_energy_infeasible",
                    message=(
                        f"Energy recomputation found "
                        f"{len(infeasible_terminal_egress)} robot(s) unable "
                        "to reach terminal parking with reserve battery."
                    ),
                    robot_ids=tuple(
                        sorted(
                            {
                                str(item.get("robot_id"))
                                for item in infeasible_terminal_egress
                            }
                        )
                    ),
                    evidence={
                        "infeasible_terminal_egress_count": len(
                            infeasible_terminal_egress
                        ),
                        "details": infeasible_terminal_egress,
                        "planning_energy_model": (
                            battery_model.planning_model_provenance()
                        ),
                        "payload_semantics": "terminal_egress_payload_is_zero",
                    },
                )
            )
        infeasible = [
            item
            for item in analysis.get("robot_energy_details", [])
            if item.get("feasible") is not True
            and item.get("segment_type") != "terminal_egress"
        ]
        if infeasible:
            violations.append(
                HardViolation(
                    code="energy_infeasible",
                    message=(
                        f"Energy recomputation found {len(infeasible)} "
                        "assignments below the reserve."
                    ),
                    robot_ids=tuple(
                        sorted({str(item.get("robot_id")) for item in infeasible})
                    ),
                    evidence={
                        "infeasible_assignment_count": len(infeasible),
                        "details": infeasible,
                        "planning_energy_model": (
                            battery_model.planning_model_provenance()
                        ),
                    },
                )
            )

    @staticmethod
    def _validate_narrow_aisle_group_capacity(
        plan: SchedulePlan,
        warehouse_map: WarehouseMap | None,
        violations: list[HardViolation],
    ) -> None:
        """Recompute explicit single-lane aisle capacity from path timelines."""

        if warehouse_map is None:
            return
        raw_capacities = warehouse_map.metadata.get(
            "narrow_aisle_capacities",
            {},
        )
        if not isinstance(raw_capacities, Mapping):
            raw_capacities = {}
        for aisle_index, aisle in enumerate(warehouse_map.narrow_aisles):
            cells = {(position.x, position.y) for position in aisle}
            if not cells:
                continue
            raw_capacity = raw_capacities.get(
                str(aisle_index),
                raw_capacities.get(
                    f"aisle_{aisle_index}",
                    raw_capacities.get("default", 1),
                ),
            )
            try:
                capacity = max(1, int(raw_capacity))
            except (TypeError, ValueError):
                capacity = 1
            occupancy: dict[int, set[str]] = defaultdict(set)
            for assignment in plan.assignments:
                if assignment.path is None:
                    continue
                for step in assignment.path.path:
                    if (step.position.x, step.position.y) in cells:
                        occupancy[int(step.t)].add(assignment.robot_id)
            for schedule in plan.robot_schedules:
                egress = schedule.terminal_egress
                if egress is None:
                    continue
                for step in egress.path.path:
                    if (step.position.x, step.position.y) in cells:
                        occupancy[int(step.t)].add(schedule.robot_id)
                if (
                    egress.hold_until is not None
                    and (
                        egress.destination_position.x,
                        egress.destination_position.y,
                    ) in cells
                ):
                    for time_step in range(
                        int(egress.planned_end_time) + 1,
                        int(egress.hold_until) + 1,
                    ):
                        occupancy[time_step].add(schedule.robot_id)
            samples = [
                (time_step, tuple(sorted(robot_ids)))
                for time_step, robot_ids in sorted(occupancy.items())
                if len(robot_ids) > capacity
            ]
            for start_time, end_time, robot_ids in (
                _merge_capacity_samples(samples)
            ):
                violations.append(
                    HardViolation(
                        code="narrow_aisle_capacity_conflict",
                        robot_ids=robot_ids,
                        message=(
                            f"Narrow aisle group {aisle_index} occupancy "
                            f"exceeds capacity {capacity} from t={start_time} "
                            f"to t={end_time}."
                        ),
                        evidence={
                            "aisle_index": aisle_index,
                            "capacity": capacity,
                            "occupancy": len(robot_ids),
                            "start_time": start_time,
                            "end_time": end_time,
                            "sample_count": end_time - start_time + 1,
                        },
                    )
                )

    @staticmethod
    def _validate_critical_rules(
        plan: SchedulePlan,
        violations: list[HardViolation],
    ) -> None:
        critical_records = [
            text
            for text in plan.violations
            if isinstance(text, str)
            and (
                "/critical]" in text.lower()
                or text.lower().startswith("critical_rule:")
            )
        ]
        if critical_records:
            violations.append(
                HardViolation(
                    code="severe_rule_violation",
                    message=(
                        f"Plan retains {len(critical_records)} explicit critical "
                        "rule violations."
                    ),
                    evidence={"records": critical_records},
                )
            )

    def apply_result(
        self,
        plan: SchedulePlan,
        result: HardConstraintResult,
    ) -> SchedulePlan:
        """Attach recomputed feasibility evidence to a copied plan."""

        updated = deepcopy(plan)
        updated.metrics.update(
            {
                "hard_constraint_feasible": result.feasible,
                "hard_violation_count": len(result.hard_violations),
                "hard_violations": [
                    asdict(item) for item in result.hard_violations
                ],
                "hard_constraints_checked": list(result.checked_constraints),
                "hard_constraint_evidence_source": (
                    "recomputed_from_plan_and_full_context"
                ),
                "charging_physics_policy": PHYSICAL_CHARGING_POLICY,
                "charging_physics_evidence": [
                    dict(item)
                    for item in result.charging_physics_evidence
                ],
            }
        )
        return updated


def _resolve_context(context: dict[str, Any] | None) -> _ValidationContext:
    raw = dict(context or {})
    state = raw.get("warehouse_state", raw.get("state"))
    if isinstance(state, Mapping):
        try:
            state = WarehouseState(**state)
        except (TypeError, ValueError):
            state = None
    if isinstance(state, WarehouseState):
        tasks_value = raw.get("tasks")
        tasks = _coerce_many(tasks_value, Task) if tasks_value is not None else ()
        robots = tuple(state.robots)
        warehouse_map = state.warehouse_map
        chargers = tuple(state.chargers)
        missing = []
        if tasks_value is None:
            missing.append("tasks")
    else:
        tasks = _coerce_many(raw.get("tasks"), Task)
        robots = _coerce_many(raw.get("robots"), Robot)
        warehouse_map = _coerce_one(raw.get("warehouse_map"), WarehouseMap)
        chargers = _coerce_many(raw.get("chargers"), Charger)
        missing = [
            name
            for name, present in (
                ("tasks", "tasks" in raw),
                ("robots", "robots" in raw),
                ("warehouse_map", "warehouse_map" in raw),
                ("chargers", "chargers" in raw),
            )
            if not present
        ]
    if not tasks and "tasks" not in missing:
        missing.append("tasks_nonempty")
    if not robots and "robots" not in missing:
        missing.append("robots_nonempty")
    if warehouse_map is None and "warehouse_map" not in missing:
        missing.append("warehouse_map_valid")
    parameters_present = "energy_parameters" in raw
    parameters = raw.get("energy_parameters", {})
    parameter_error = None
    if parameters_present and not isinstance(parameters, Mapping):
        parameter_error = (
            "energy_parameters must be a mapping when explicitly provided; "
            f"observed_type={type(parameters).__name__}"
        )
    return _ValidationContext(
        tasks=tuple(tasks),
        robots=tuple(robots),
        warehouse_map=warehouse_map,
        chargers=tuple(chargers),
        missing_fields=tuple(sorted(set(missing))),
        energy_parameters=(
            {str(key): value for key, value in parameters.items()}
            if isinstance(parameters, Mapping)
            else {}
        ),
        energy_parameter_error=parameter_error,
    )


def _coerce_many(value: Any, model: type[Any]) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    result = []
    for item in value:
        if isinstance(item, model):
            result.append(item)
        elif isinstance(item, Mapping):
            try:
                result.append(model(**item))
            except (TypeError, ValueError):
                continue
    return tuple(result)


def _coerce_one(value: Any, model: type[Any]) -> Any | None:
    if isinstance(value, model):
        return value
    if isinstance(value, Mapping):
        try:
            return model(**value)
        except (TypeError, ValueError):
            return None
    return None


def _resource_capacities(
    warehouse_map: WarehouseMap | None,
    chargers: Iterable[Charger],
) -> dict[tuple[int, int], int]:
    capacities, _ = resource_capacity_map(warehouse_map, chargers)
    if warehouse_map is None:
        return capacities
    metadata = warehouse_map.metadata
    raw_terminal = metadata.get("terminal_parking", {})
    if not isinstance(raw_terminal, Mapping):
        return capacities
    raw_bays = raw_terminal.get("bays", [])
    if not isinstance(raw_bays, list):
        return capacities
    raw_resources = metadata.get("resource_capacities", {})
    parking_capacities = (
        raw_resources.get("parking_bays", {})
        if isinstance(raw_resources, Mapping)
        else {}
    )
    if not isinstance(parking_capacities, Mapping):
        parking_capacities = {}
    for bay in raw_bays:
        if not isinstance(bay, Mapping):
            continue
        position = bay.get("position")
        if not isinstance(position, Mapping):
            continue
        try:
            x, y = int(position["x"]), int(position["y"])
            raw_capacity = parking_capacities.get(
                f"{x},{y}",
                bay.get("capacity", 1),
            )
            capacities[(x, y)] = max(1, int(raw_capacity))
        except (KeyError, TypeError, ValueError):
            continue
    return capacities


def _step_dict(step: Any) -> dict[str, Any]:
    return {
        "t": int(step.t),
        "position": {
            "x": int(step.position.x),
            "y": int(step.position.y),
        },
    }


def _merge_capacity_samples(
    samples: list[tuple[int, tuple[str, ...]]],
) -> list[tuple[int, int, tuple[str, ...]]]:
    """Merge consecutive samples for the same robot set into one event."""

    if not samples:
        return []
    merged: list[tuple[int, int, tuple[str, ...]]] = []
    start_time, previous_time = samples[0][0], samples[0][0]
    robot_ids = samples[0][1]
    for time_step, current_robot_ids in samples[1:]:
        if time_step == previous_time + 1 and current_robot_ids == robot_ids:
            previous_time = time_step
            continue
        merged.append((start_time, previous_time, robot_ids))
        start_time = previous_time = time_step
        robot_ids = current_robot_ids
    merged.append((start_time, previous_time, robot_ids))
    return merged


def _merge_charger_capacity_samples(
    samples: list[tuple[int, tuple[tuple[str, int], ...]]],
) -> list[tuple[int, int, tuple[tuple[str, int], ...]]]:
    """Merge adjacent overload samples for the same charger action set."""

    if not samples:
        return []
    merged: list[
        tuple[int, int, tuple[tuple[str, int], ...]]
    ] = []
    start_time, previous_time = samples[0][0], samples[0][0]
    bindings = samples[0][1]
    for time_step, current_bindings in samples[1:]:
        if time_step == previous_time + 1 and current_bindings == bindings:
            previous_time = time_step
            continue
        merged.append((start_time, previous_time, bindings))
        start_time = previous_time = time_step
        bindings = current_bindings
    merged.append((start_time, previous_time, bindings))
    return merged
