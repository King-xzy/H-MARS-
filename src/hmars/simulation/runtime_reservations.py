"""Runtime reservation context and fail-closed merged-plan validation.

Dynamic replanning cannot validate a local candidate in isolation: the
candidate shares robot calendars, map cells, directed edges, and finite
resources with the unaffected suffix of the active plan.  This module builds
that retained context and independently validates the merged plan before the
simulation is allowed to adopt it.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any, Iterable

from hmars.algorithms.charging_physics import (
    charging_step_gain,
    required_charging_steps,
)
from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import (
    Charger,
    Position,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    WarehouseMap,
)
from hmars.core.resource_capacity import (
    physical_charger_capacity_for,
    resource_capacity_map,
)
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.runtime_state import RuntimeStateStore


@dataclass(frozen=True)
class RobotCalendarInterval:
    """One retained robot commitment in the future execution calendar."""

    robot_id: str
    task_id: str
    start_time: int
    end_time: int
    start_position: tuple[int, int] | None
    end_position: tuple[int, int] | None


@dataclass
class RuntimeReservationContext:
    """Time-space/resource context retained while a local suffix is replanned."""

    current_time: int
    horizon: int
    reservation_table: ReservationTable
    robot_calendars: dict[str, tuple[RobotCalendarInterval, ...]]
    robot_available_time: dict[str, int]
    resource_capacities: dict[tuple[int, int], int]
    resource_types: dict[tuple[int, int], str]
    blocked_cells: set[tuple[int, int]]
    preserved_task_ids: tuple[str, ...]
    charger_id_reservations: dict[tuple[str, int], set[str]] = field(
        default_factory=dict
    )
    terminal_dwell_steps: int = 2

    @classmethod
    def build(
        cls,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        warehouse_map: WarehouseMap,
        chargers: list[Charger],
        *,
        affected_task_ids: set[str],
        affected_egress_robot_ids: set[str] | None = None,
        replanned_robot_ids: set[str] | None = None,
        current_time: int,
        blocked_cells: Iterable[tuple[int, int]] = (),
        terminal_dwell_steps: int = 2,
        horizon_padding: int = 20,
        minimum_horizon: int | None = None,
    ) -> "RuntimeReservationContext":
        """Build reservations for the unaffected future plan and live robots."""

        retained = [
            assignment
            for assignment in current_plan.assignments
            if assignment.task_id not in affected_task_ids
            and not _runtime_task_completed(runtime_store, assignment.task_id)
            and _assignment_end(assignment) > current_time
        ]
        affected_egress_robots = set(affected_egress_robot_ids or ())
        locally_replanned_robots = set(replanned_robot_ids or ())
        retained_egresses = {
            schedule.robot_id: schedule.terminal_egress
            for schedule in current_plan.robot_schedules
            if schedule.terminal_egress is not None
            and schedule.terminal_egress.after_task_id not in affected_task_ids
            and schedule.robot_id not in affected_egress_robots
            and int(schedule.terminal_egress.planned_end_time) > int(current_time)
        }
        latest = max(
            [*(_assignment_end(item) for item in retained), *(
                int(egress.planned_end_time)
                for egress in retained_egresses.values()
            )],
            default=current_time,
        )
        horizon = max(
            max(current_time, latest) + max(1, int(horizon_padding)),
            int(minimum_horizon) if minimum_horizon is not None else current_time,
        )
        dwell_steps = max(0, int(terminal_dwell_steps))
        capacities, resource_types = _resource_capacity_map(warehouse_map, chargers)
        table = ReservationTable()
        for location, capacity in capacities.items():
            table.set_vertex_capacity(Position(x=location[0], y=location[1]), capacity)
        table.configure_narrow_aisles(warehouse_map)

        calendars: dict[str, list[RobotCalendarInterval]] = defaultdict(list)
        grouped: dict[str, list[ScheduleAssignment]] = defaultdict(list)
        for assignment in retained:
            grouped[assignment.robot_id].append(assignment)
            calendars[assignment.robot_id].append(_calendar_interval(assignment))
        for robot_id, egress in retained_egresses.items():
            steps = egress.path.path
            calendars[robot_id].append(
                RobotCalendarInterval(
                    robot_id=robot_id,
                    task_id=f"terminal_egress:{egress.egress_id}",
                    start_time=int(egress.planned_start_time),
                    end_time=int(egress.planned_end_time),
                    start_position=(
                        (steps[0].position.x, steps[0].position.y)
                        if steps
                        else None
                    ),
                    end_position=(
                        (steps[-1].position.x, steps[-1].position.y)
                        if steps
                        else None
                    ),
                )
            )

        # Every physical robot occupies its observed cell at the trigger time.
        # Retained plan suffixes then reserve paths, inter-task waits, and a
        # physical terminal occupancy through the validation horizon. Candidate
        # planners ignore only their own
        # reservations and therefore still avoid every other robot.
        for robot_id, runtime_robot in runtime_store.robots.items():
            assignments = sorted(
                grouped.get(robot_id, []),
                key=lambda item: (_assignment_start(item), _assignment_end(item), item.task_id),
            )
            cursor_time = current_time
            cursor_position = runtime_robot.position
            table.reserve_vertex(robot_id, cursor_position, current_time)
            for assignment in assignments:
                future_steps = [
                    step for step in (assignment.path.path if assignment.path is not None else [])
                    if step.t > current_time
                ]
                if not future_steps:
                    continue
                first = future_steps[0]
                for time_step in range(cursor_time + 1, first.t):
                    table.reserve_vertex(robot_id, cursor_position, time_step)
                previous_position = cursor_position
                previous_time = cursor_time
                for step in future_steps:
                    table.reserve_vertex(robot_id, step.position, step.t)
                    if int(step.t) == int(previous_time) + 1:
                        table.reserve_edge(
                            robot_id,
                            previous_position,
                            step.position,
                            step.t,
                        )
                    previous_position = step.position
                    previous_time = step.t
                cursor_time = future_steps[-1].t
                cursor_position = future_steps[-1].position
            egress = retained_egresses.get(robot_id)
            egress_steps = [
                step
                for step in (egress.path.path if egress is not None else [])
                if step.t > current_time
            ]
            if egress_steps:
                first = egress_steps[0]
                for time_step in range(cursor_time + 1, first.t):
                    table.reserve_vertex(robot_id, cursor_position, time_step)
                previous_position = cursor_position
                previous_time = cursor_time
                for step in egress_steps:
                    table.reserve_vertex(robot_id, step.position, step.t)
                    if int(step.t) == int(previous_time) + 1:
                        table.reserve_edge(
                            robot_id,
                            previous_position,
                            step.position,
                            step.t,
                        )
                    previous_position = step.position
                    previous_time = step.t
                cursor_time = egress_steps[-1].t
                cursor_position = egress_steps[-1].position
            terminal_end = horizon
            for time_step in range(cursor_time + 1, terminal_end + 1):
                table.reserve_vertex(robot_id, cursor_position, time_step)

        calendar_payload = {
            robot_id: tuple(sorted(items, key=lambda item: (item.start_time, item.end_time, item.task_id)))
            for robot_id, items in calendars.items()
        }
        available = {
            robot_id: max(
                current_time,
                max((interval.end_time + 1 for interval in calendar_payload.get(robot_id, ())), default=current_time),
            )
            for robot_id in runtime_store.robots
        }
        charger_id_reservations = _preserved_charger_id_reservations(
            current_plan,
            chargers,
            affected_task_ids=affected_task_ids,
            replanned_robot_ids=locally_replanned_robots,
            current_time=current_time,
        )
        return cls(
            current_time=current_time,
            horizon=horizon,
            reservation_table=table,
            robot_calendars=calendar_payload,
            robot_available_time=available,
            resource_capacities=capacities,
            resource_types=resource_types,
            blocked_cells={
                (position.x, position.y) for position in warehouse_map.obstacles
            }
            | {tuple(item) for item in blocked_cells},
            preserved_task_ids=tuple(sorted(item.task_id for item in retained)),
            charger_id_reservations=charger_id_reservations,
            terminal_dwell_steps=dwell_steps,
        )

    def to_metadata(self) -> dict[str, Any]:
        """Return compact, JSON-safe diagnostics for a ReplanResult."""

        return {
            "current_time": self.current_time,
            "horizon": self.horizon,
            "preserved_task_ids": list(self.preserved_task_ids),
            "retained_terminal_egress_ids": sorted(
                interval.task_id.removeprefix("terminal_egress:")
                for intervals in self.robot_calendars.values()
                for interval in intervals
                if interval.task_id.startswith("terminal_egress:")
            ),
            "robot_calendars": {
                robot_id: [asdict(interval) for interval in intervals]
                for robot_id, intervals in self.robot_calendars.items()
            },
            "robot_available_time": dict(self.robot_available_time),
            "reserved_vertex_count": len(self.reservation_table.vertex_reservations),
            "reserved_edge_count": len(self.reservation_table.edge_reservations),
            "resource_capacity_count": len(self.resource_capacities),
            "physical_charger_reservation_slot_count": sum(
                len(robot_ids)
                for robot_ids in self.charger_id_reservations.values()
            ),
            "physical_charger_reservation_ids": sorted(
                {charger_id for charger_id, _ in self.charger_id_reservations}
            ),
            "narrow_aisle_group_count": len(
                self.reservation_table.group_capacities
            ),
            "terminal_dwell_steps": self.terminal_dwell_steps,
        }


@dataclass(frozen=True)
class MergedPlanSafetyResult:
    """Deterministic structural validation result for an adopted plan."""

    feasible: bool
    violations: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    checked_assignment_count: int = 0
    checked_horizon: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "violations": [dict(item) for item in self.violations],
            "checked_assignment_count": self.checked_assignment_count,
            "checked_horizon": self.checked_horizon,
        }


class MergedPlanSafetyValidator:
    """Recompute merged-plan structure and reject uncertainty fail-closed."""

    def validate(
        self,
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        warehouse_map: WarehouseMap,
        chargers: list[Charger],
        *,
        current_time: int,
        blocked_cells: Iterable[tuple[int, int]] = (),
        terminal_dwell_steps: int = 2,
        movement_energy_rate_per_edge: float = 0.2,
        idle_energy_rate_per_step: float = 0.0,
        execution_affected_task_ids: set[str] | None = None,
        execution_affected_robot_ids: set[str] | None = None,
    ) -> MergedPlanSafetyResult:
        violations: list[dict[str, Any]] = []
        blocked = {(item.x, item.y) for item in warehouse_map.obstacles} | {
            tuple(item) for item in blocked_cells
        }
        capacities, resource_types = _resource_capacity_map(warehouse_map, chargers)
        schedule_counts: dict[str, int] = defaultdict(int)
        for schedule in plan.robot_schedules:
            schedule_counts[schedule.robot_id] += 1
        for robot_id, count in sorted(schedule_counts.items()):
            if count > 1:
                violations.append(
                    _violation(
                        "duplicate_robot_schedule",
                        robot_ids=[robot_id],
                        schedule_count=count,
                    )
                )
        seen_tasks: dict[str, str] = {}
        future_assignments: list[ScheduleAssignment] = []

        for assignment in plan.assignments:
            if _runtime_task_completed(runtime_store, assignment.task_id):
                continue
            if _assignment_end(assignment) <= current_time:
                continue
            if assignment.task_id in seen_tasks:
                violations.append(
                    _violation(
                        "duplicate_task_assignment",
                        task_id=assignment.task_id,
                        robot_ids=sorted({seen_tasks[assignment.task_id], assignment.robot_id}),
                    )
                )
            else:
                seen_tasks[assignment.task_id] = assignment.robot_id
            runtime_task = runtime_store.get_task(assignment.task_id)
            if (
                runtime_task is not None
                and runtime_task.pickup_done
                and runtime_task.assigned_robot_id
                and runtime_task.assigned_robot_id != assignment.robot_id
            ):
                violations.append(
                    _violation(
                        "carried_task_robot_mismatch",
                        task_id=assignment.task_id,
                        robot_ids=sorted(
                            {
                                str(runtime_task.assigned_robot_id),
                                assignment.robot_id,
                            }
                        ),
                        carrying_robot_id=str(runtime_task.assigned_robot_id),
                        proposed_robot_id=assignment.robot_id,
                    )
                )
            if assignment.path is None or not assignment.path.path:
                violations.append(
                    _violation(
                        "missing_future_path",
                        task_id=assignment.task_id,
                        robot_ids=[assignment.robot_id],
                    )
                )
                continue
            if assignment.path.robot_id != assignment.robot_id:
                violations.append(
                    _violation(
                        "path_robot_mismatch",
                        task_id=assignment.task_id,
                        robot_ids=[assignment.robot_id, assignment.path.robot_id],
                    )
                )
            self._validate_path(
                assignment,
                current_time,
                blocked,
                warehouse_map.width,
                warehouse_map.height,
                violations,
            )
            future_assignments.append(assignment)

        if execution_affected_task_ids is not None:
            missing_required = sorted(
                task_id
                for task_id in execution_affected_task_ids
                if not _runtime_task_completed(runtime_store, task_id)
                and task_id not in seen_tasks
            )
            for task_id in missing_required:
                violations.append(
                    _violation("missing_required_assignment", task_id=task_id)
                )

        future_egresses: dict[str, Any] = {}
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is None or int(egress.planned_end_time) <= int(current_time):
                continue
            if egress.robot_id != schedule.robot_id:
                violations.append(
                    _violation(
                        "terminal_egress_robot_mismatch",
                        robot_ids=sorted({schedule.robot_id, egress.robot_id}),
                        egress_id=egress.egress_id,
                    )
                )
                continue
            self._validate_terminal_egress(
                egress,
                current_time,
                blocked,
                warehouse_map.width,
                warehouse_map.height,
                violations,
            )
            future_egresses[schedule.robot_id] = egress

        grouped: dict[str, list[ScheduleAssignment]] = defaultdict(list)
        for assignment in future_assignments:
            grouped[assignment.robot_id].append(assignment)
        self._validate_robot_calendars(
            grouped,
            future_egresses,
            runtime_store,
            current_time,
            violations,
        )
        self._validate_charging_and_energy(
            plan,
            grouped,
            future_egresses,
            runtime_store,
            warehouse_map,
            chargers,
            current_time,
            max(0.0, float(movement_energy_rate_per_edge)),
            max(0.0, float(idle_energy_rate_per_step)),
            violations,
        )

        occupancy, movements, horizon = self._build_occupancy(
            grouped,
            future_egresses,
            plan.robot_schedules,
            runtime_store,
            current_time,
            terminal_dwell_steps=max(0, int(terminal_dwell_steps)),
        )
        for (position, time_step), robot_ids in sorted(
            occupancy.items(),
            key=lambda item: (item[0][1], item[0][0]),
        ):
            unique_robots = sorted(set(robot_ids))
            capacity = capacities.get(position, 1)
            if len(unique_robots) > capacity:
                violations.append(
                    _violation(
                        "shared_resource_capacity"
                        if position in capacities
                        else "vertex_conflict",
                        time_step=time_step,
                        location={"x": position[0], "y": position[1]},
                        robot_ids=unique_robots,
                        capacity=capacity,
                        resource_type=resource_types.get(position),
                    )
                )

        violations.extend(
            _narrow_aisle_capacity_violations(
                occupancy,
                warehouse_map,
            )
        )

        movement_index: dict[tuple[int, str], tuple[tuple[int, int], tuple[int, int]]] = {}
        for robot_id, time_step, from_pos, to_pos in movements:
            if from_pos == to_pos:
                continue
            movement_index[(time_step, robot_id)] = (from_pos, to_pos)
        by_time: dict[int, list[str]] = defaultdict(list)
        for time_step, robot_id in movement_index:
            by_time[time_step].append(robot_id)
        for time_step, robot_ids in by_time.items():
            for left, right in combinations(sorted(robot_ids), 2):
                left_edge = movement_index[(time_step, left)]
                right_edge = movement_index[(time_step, right)]
                if left_edge[0] == right_edge[1] and left_edge[1] == right_edge[0]:
                    violations.append(
                        _violation(
                            "edge_swap_conflict",
                            time_step=time_step,
                            robot_ids=[left, right],
                            edge=[
                                {"x": left_edge[0][0], "y": left_edge[0][1]},
                                {"x": left_edge[1][0], "y": left_edge[1][1]},
                            ],
                        )
                    )

        if execution_affected_task_ids is not None:
            violations.extend(
                self._validate_execution_preview(
                    plan,
                    runtime_store,
                    capacities,
                    current_time=current_time,
                    horizon=horizon,
                    blocked_cells=blocked,
                    affected_task_ids=set(execution_affected_task_ids),
                    affected_robot_ids=set(execution_affected_robot_ids or ()),
                    movement_energy_rate_per_edge=max(
                        0.0,
                        float(movement_energy_rate_per_edge),
                    ),
                    idle_energy_rate_per_step=max(
                        0.0,
                        float(idle_energy_rate_per_step),
                    ),
                    maximum_violation_samples=100,
                )
            )

        # Stable de-duplication keeps attempt traces readable without hiding
        # distinct times or robot pairs.
        unique: list[dict[str, Any]] = []
        fingerprints: set[str] = set()
        for violation in violations:
            fingerprint = repr(sorted(violation.items(), key=lambda item: item[0]))
            if fingerprint not in fingerprints:
                fingerprints.add(fingerprint)
                unique.append(violation)
        return MergedPlanSafetyResult(
            feasible=not unique,
            violations=tuple(unique),
            checked_assignment_count=len(future_assignments),
            checked_horizon=horizon,
        )

    @staticmethod
    def _validate_execution_preview(
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        capacities: dict[tuple[int, int], int],
        *,
        current_time: int,
        horizon: int,
        blocked_cells: set[tuple[int, int]],
        affected_task_ids: set[str],
        affected_robot_ids: set[str],
        movement_energy_rate_per_edge: float,
        idle_energy_rate_per_step: float,
        maximum_violation_samples: int,
    ) -> list[dict[str, Any]]:
        """Replay the candidate with the same engine used by simulation.

        Static occupancy assumes every time-expanded sample is followed.  The
        runtime engine can instead hold a robot at a newly blocked cell or
        reject a discontinuous step.  Replaying on a deep copy closes that
        semantic gap before a plan is adopted, while leaving the live store
        untouched.
        """

        preview = deepcopy(runtime_store)
        preview.blocked_cells.update(blocked_cells)
        preview.apply_plan(
            plan,
            current_time,
            affected_task_ids=set(affected_task_ids),
            affected_robot_ids=set(affected_robot_ids),
        )
        engine = ExecutionEngine(
            battery_consumption_per_step=movement_energy_rate_per_edge,
            idle_battery_consumption_per_step=idle_energy_rate_per_step,
        )
        violations: list[dict[str, Any]] = []
        sample_limit = max(1, int(maximum_violation_samples))

        for time_step in range(int(current_time) + 1, int(horizon) + 1):
            before = {
                robot_id: (int(robot.position.x), int(robot.position.y))
                for robot_id, robot in preview.robots.items()
            }
            notes = engine.step(time_step, plan, preview)
            for note in notes:
                if (
                    "Rejected discontinuous" not in note
                    and "path was discontinuous" not in note
                ):
                    continue
                violations.append(
                    _violation(
                        "execution_preview_path_discontinuity",
                        time_step=time_step,
                        message=note,
                    )
                )
                if len(violations) >= sample_limit:
                    break

            occupancy: dict[tuple[int, int], list[Any]] = defaultdict(list)
            for robot in preview.robots.values():
                metadata = robot.metadata if isinstance(robot.metadata, dict) else {}
                if (
                    metadata.get("occupancy_released") is True
                    and metadata.get("lifecycle_state")
                    in {"off_map", "parked_outside_shared_space"}
                ):
                    continue
                occupancy[(int(robot.position.x), int(robot.position.y))].append(
                    robot
                )
            for position, robots in sorted(occupancy.items()):
                capacity = int(capacities.get(position, 1))
                if position in capacities:
                    if len(robots) > capacity:
                        violations.append(
                            _violation(
                                "execution_preview_shared_resource_capacity",
                                time_step=time_step,
                                location={"x": position[0], "y": position[1]},
                                robot_ids=sorted(robot.robot_id for robot in robots),
                                capacity=capacity,
                                observed_occupancy=len(robots),
                            )
                        )
                    continue
                active = [
                    robot
                    for robot in robots
                    if str(robot.status).lower().endswith("busy")
                    or bool(robot.current_task_id)
                ]
                if len(robots) > 1 and active:
                    violations.append(
                        _violation(
                            "execution_preview_vertex_conflict",
                            time_step=time_step,
                            location={"x": position[0], "y": position[1]},
                            robot_ids=sorted(robot.robot_id for robot in robots),
                            capacity=1,
                        )
                    )

            after = {
                robot_id: (int(robot.position.x), int(robot.position.y))
                for robot_id, robot in preview.robots.items()
            }
            moved = [
                robot_id
                for robot_id in sorted(after)
                if before.get(robot_id) is not None
                and before[robot_id] != after[robot_id]
            ]
            for left, right in combinations(moved, 2):
                if before[left] == after[right] and before[right] == after[left]:
                    violations.append(
                        _violation(
                            "execution_preview_edge_swap_conflict",
                            time_step=time_step,
                            robot_ids=[left, right],
                            edge=[
                                {"x": before[left][0], "y": before[left][1]},
                                {"x": after[left][0], "y": after[left][1]},
                            ],
                        )
                    )
            if len(violations) >= sample_limit:
                break

        for task_id in sorted(affected_task_ids):
            task = preview.get_task(task_id)
            if task is None:
                violations.append(
                    _violation("execution_preview_missing_task", task_id=task_id)
                )
            elif task.status == TaskStatus.FAILED:
                violations.append(
                    _violation("execution_preview_task_failed", task_id=task_id)
                )
            elif task.status != TaskStatus.COMPLETED:
                violations.append(
                    _violation(
                        "execution_preview_unfinished_task",
                        task_id=task_id,
                        checked_horizon=int(horizon),
                        runtime_status=str(task.status),
                    )
                )
        return violations[:sample_limit]

    @staticmethod
    def _validate_terminal_egress(
        egress: Any,
        current_time: int,
        blocked: set[tuple[int, int]],
        map_width: int,
        map_height: int,
        violations: list[dict[str, Any]],
    ) -> None:
        """Validate the typed post-service path independently from a task."""

        steps = list(egress.path.path)
        if not steps:
            violations.append(
                _violation(
                    "terminal_egress_path_missing",
                    robot_ids=[egress.robot_id],
                    egress_id=egress.egress_id,
                )
            )
            return
        if (
            int(steps[0].t) != int(egress.planned_start_time)
            or int(steps[-1].t) != int(egress.planned_end_time)
        ):
            violations.append(
                _violation(
                    "terminal_egress_interval_mismatch",
                    robot_ids=[egress.robot_id],
                    egress_id=egress.egress_id,
                    path_start=int(steps[0].t),
                    path_end=int(steps[-1].t),
                    planned_start=int(egress.planned_start_time),
                    planned_end=int(egress.planned_end_time),
                )
            )
        if steps[-1].position != egress.destination_position:
            violations.append(
                _violation(
                    "terminal_egress_destination_mismatch",
                    robot_ids=[egress.robot_id],
                    egress_id=egress.egress_id,
                )
            )
        previous = None
        for step in steps:
            if int(step.t) <= int(current_time):
                continue
            position = (int(step.position.x), int(step.position.y))
            if not (0 <= position[0] < map_width and 0 <= position[1] < map_height):
                violations.append(
                    _violation(
                        "terminal_egress_out_of_bounds",
                        robot_ids=[egress.robot_id],
                        egress_id=egress.egress_id,
                        time_step=int(step.t),
                        location={"x": position[0], "y": position[1]},
                    )
                )
            if position in blocked:
                violations.append(
                    _violation(
                        "terminal_egress_blocked_cell",
                        robot_ids=[egress.robot_id],
                        egress_id=egress.egress_id,
                        time_step=int(step.t),
                        location={"x": position[0], "y": position[1]},
                    )
                )
            if previous is not None:
                distance = abs(step.position.x - previous.position.x) + abs(
                    step.position.y - previous.position.y
                )
                if int(step.t) != int(previous.t) + 1 or distance > 1:
                    violations.append(
                        _violation(
                            "terminal_egress_path_discontinuity",
                            robot_ids=[egress.robot_id],
                            egress_id=egress.egress_id,
                            time_step=int(step.t),
                            distance=distance,
                        )
                    )
                    break
            previous = step

    @staticmethod
    def _validate_path(
        assignment: ScheduleAssignment,
        current_time: int,
        blocked: set[tuple[int, int]],
        map_width: int,
        map_height: int,
        violations: list[dict[str, Any]],
    ) -> None:
        steps = assignment.path.path if assignment.path is not None else []
        previous = None
        for step in steps:
            if step.t <= current_time:
                continue
            position = (step.position.x, step.position.y)
            if not (0 <= position[0] < map_width and 0 <= position[1] < map_height):
                violations.append(
                    _violation(
                        "out_of_bounds_path",
                        task_id=assignment.task_id,
                        robot_ids=[assignment.robot_id],
                        time_step=step.t,
                        location={"x": position[0], "y": position[1]},
                    )
                )
            if position in blocked:
                violations.append(
                    _violation(
                        "blocked_cell_traversal",
                        task_id=assignment.task_id,
                        robot_ids=[assignment.robot_id],
                        time_step=step.t,
                        location={"x": position[0], "y": position[1]},
                    )
                )
            if previous is not None:
                if step.t != previous.t + 1:
                    violations.append(
                        _violation(
                            "non_contiguous_path_time",
                            task_id=assignment.task_id,
                            robot_ids=[assignment.robot_id],
                            time_step=step.t,
                        )
                    )
                distance = abs(step.position.x - previous.position.x) + abs(
                    step.position.y - previous.position.y
                )
                if distance > 1:
                    violations.append(
                        _violation(
                            "non_contiguous_path_position",
                            task_id=assignment.task_id,
                            robot_ids=[assignment.robot_id],
                            time_step=step.t,
                            distance=distance,
                        )
                    )
            previous = step

    @staticmethod
    def _validate_robot_calendars(
        grouped: dict[str, list[ScheduleAssignment]],
        terminal_egresses: dict[str, Any],
        runtime_store: RuntimeStateStore,
        current_time: int,
        violations: list[dict[str, Any]],
    ) -> None:
        for robot_id in sorted(set(grouped) | set(terminal_egresses)):
            assignments = grouped.get(robot_id, [])
            ordered = sorted(assignments, key=lambda item: (_assignment_start(item), _assignment_end(item), item.task_id))
            egress = terminal_egresses.get(robot_id)
            runtime_robot = runtime_store.get_robot(robot_id)
            first_future = next(
                (
                    item
                    for item in ordered
                    if item.path is not None and item.path.path and _assignment_end(item) > current_time
                ),
                None,
            )
            if runtime_robot is None:
                violations.append(_violation("missing_runtime_robot", robot_ids=[robot_id]))
            elif first_future is not None:
                first_step = next(
                    (step for step in first_future.path.path if step.t > current_time),
                    None,
                )
                if (
                    first_step is not None
                    and (
                        abs(
                            int(first_step.position.x)
                            - int(runtime_robot.position.x)
                        )
                        + abs(
                            int(first_step.position.y)
                            - int(runtime_robot.position.y)
                        )
                    )
                    > (
                        1
                        if int(first_step.t) == int(current_time) + 1
                        else 0
                    )
                ):
                    violations.append(
                        _violation(
                            "runtime_start_discontinuity",
                            task_id=first_future.task_id,
                            robot_ids=[robot_id],
                            time_step=first_step.t,
                            observed_time=current_time,
                            missing_prefix_steps=max(
                                0,
                                int(first_step.t) - int(current_time),
                            ),
                        )
                    )
            elif egress is not None and egress.path.path:
                first_step = next(
                    (
                        step
                        for step in egress.path.path
                        if int(step.t) > int(current_time)
                    ),
                    None,
                )
                if first_step is not None:
                    distance = abs(
                        int(first_step.position.x)
                        - int(runtime_robot.position.x)
                    ) + abs(
                        int(first_step.position.y)
                        - int(runtime_robot.position.y)
                    )
                    allowed_distance = (
                        1
                        if int(first_step.t) == int(current_time) + 1
                        else 0
                    )
                    if distance > allowed_distance:
                        violations.append(
                            _violation(
                                "terminal_egress_runtime_start_discontinuity",
                                robot_ids=[robot_id],
                                egress_id=egress.egress_id,
                                time_step=int(first_step.t),
                                distance=distance,
                            )
                        )
            for previous, current in zip(ordered, ordered[1:]):
                previous_end = _assignment_end(previous)
                current_start = _assignment_start(current)
                if current_start <= previous_end:
                    violations.append(
                        _violation(
                            "robot_calendar_overlap",
                            robot_ids=[robot_id],
                            task_ids=[previous.task_id, current.task_id],
                            previous_end=previous_end,
                            current_start=current_start,
                        )
                    )
                    continue
                previous_position = _last_position(previous)
                current_position = _first_position(current)
                if (
                    previous_position is not None
                    and current_position is not None
                    and previous_position != current_position
                ):
                    violations.append(
                        _violation(
                            "inter_task_position_discontinuity",
                            robot_ids=[robot_id],
                            task_ids=[previous.task_id, current.task_id],
                            previous_end_position={
                                "x": previous_position[0],
                                "y": previous_position[1],
                            },
                            current_start_position={
                                "x": current_position[0],
                                "y": current_position[1],
                            },
                        )
                    )
            if egress is not None and ordered and egress.path.path:
                previous = max(
                    ordered,
                    key=lambda item: (_assignment_end(item), item.task_id),
                )
                previous_position = _last_position(previous)
                first_step = egress.path.path[0]
                distance = (
                    abs(previous_position[0] - int(first_step.position.x))
                    + abs(previous_position[1] - int(first_step.position.y))
                    if previous_position is not None
                    else 0
                )
                if (
                    int(egress.planned_start_time)
                    != int(_assignment_end(previous)) + 1
                    or distance > 1
                ):
                    violations.append(
                        _violation(
                            "terminal_egress_handoff_discontinuity",
                            robot_ids=[robot_id],
                            task_id=previous.task_id,
                            egress_id=egress.egress_id,
                            task_end=int(_assignment_end(previous)),
                            egress_start=int(egress.planned_start_time),
                            distance=distance,
                        )
                    )

    @staticmethod
    def _validate_charging_and_energy(
        plan: SchedulePlan,
        grouped: dict[str, list[ScheduleAssignment]],
        terminal_egresses: dict[str, Any],
        runtime_store: RuntimeStateStore,
        warehouse_map: WarehouseMap,
        chargers: list[Charger],
        current_time: int,
        movement_energy_rate_per_edge: float,
        idle_energy_rate_per_step: float,
        violations: list[dict[str, Any]],
    ) -> None:
        """Fail closed when a merged suffix loses charge or cannot execute it."""

        schedules_by_robot: dict[str, list[RobotTaskSequence]] = defaultdict(list)
        for schedule in plan.robot_schedules:
            schedules_by_robot[schedule.robot_id].append(schedule)
        expected_local = int(
            plan.metrics.get("runtime_local_planned_charging_action_count", 0)
            if isinstance(plan.metrics, dict)
            else 0
        )
        actual_future = sum(
            int(action.planned_end_time) > int(current_time)
            for schedule in plan.robot_schedules
            for action in schedule.charging_actions
        )
        if expected_local > actual_future:
            violations.append(
                _violation(
                    "charging_action_loss",
                    expected_local_charging_actions=expected_local,
                    preserved_future_charging_actions=actual_future,
                )
            )

        charging_cells = {
            (int(position.x), int(position.y))
            for position in warehouse_map.charging_zones
        }
        chargers_by_id: dict[str, list[Charger]] = defaultdict(list)
        chargers_by_position: dict[tuple[int, int], list[Charger]] = (
            defaultdict(list)
        )
        for charger in chargers:
            chargers_by_id[str(charger.charger_id)].append(charger)
            chargers_by_position[
                (int(charger.position.x), int(charger.position.y))
            ].append(charger)
        charger_id_occupancy: dict[
            tuple[str, int],
            list[tuple[str, int]],
        ] = defaultdict(list)
        charger_id_capacities: dict[str, int] = {}
        for robot_id in sorted(
            set(grouped) | set(terminal_egresses) | set(schedules_by_robot)
        ):
            assignments = grouped.get(robot_id, [])
            runtime_robot = runtime_store.get_robot(robot_id)
            if runtime_robot is None:
                continue
            path_by_time: dict[int, tuple[int, int]] = {}
            for assignment in assignments:
                if assignment.path is None:
                    continue
                for step in assignment.path.path:
                    if step.t <= current_time:
                        continue
                    key = (int(step.position.x), int(step.position.y))
                    existing = path_by_time.get(int(step.t))
                    if existing is not None and existing != key:
                        continue
                    path_by_time[int(step.t)] = key
            egress = terminal_egresses.get(robot_id)
            if egress is not None:
                for step in egress.path.path:
                    if int(step.t) <= int(current_time):
                        continue
                    key = (int(step.position.x), int(step.position.y))
                    existing = path_by_time.get(int(step.t))
                    if existing is not None and existing != key:
                        violations.append(
                            _violation(
                                "terminal_egress_calendar_overlap",
                                robot_ids=[robot_id],
                                egress_id=egress.egress_id,
                                time_step=int(step.t),
                            )
                        )
                        continue
                    path_by_time[int(step.t)] = key

            for schedule in schedules_by_robot.get(robot_id, []):
                for step in schedule.route:
                    if int(step.t) <= int(current_time):
                        continue
                    key = (int(step.position.x), int(step.position.y))
                    existing = path_by_time.get(int(step.t))
                    if existing is not None and existing != key:
                        violations.append(
                            _violation(
                                "robot_schedule_route_overlap",
                                robot_ids=[robot_id],
                                time_step=int(step.t),
                            )
                        )
                        continue
                    path_by_time[int(step.t)] = key

            actions = sorted(
                (
                    action
                    for schedule in schedules_by_robot.get(robot_id, [])
                    for action in schedule.charging_actions
                    if int(action.planned_end_time) > int(current_time)
                ),
                key=lambda action: (
                    int(action.planned_start_time),
                    int(action.planned_end_time),
                ),
            )
            for previous_action, current_action in zip(
                actions,
                actions[1:],
            ):
                if int(current_action.planned_start_time) < int(
                    previous_action.planned_end_time
                ):
                    violations.append(
                        _violation(
                            "charging_action_overlap",
                            robot_ids=[robot_id],
                            first_interval=[
                                int(previous_action.planned_start_time),
                                int(previous_action.planned_end_time),
                            ],
                            second_interval=[
                                int(current_action.planned_start_time),
                                int(current_action.planned_end_time),
                            ],
                        )
                    )
            charging_rates: dict[int, float] = {}
            for action_index, action in enumerate(actions):
                action_start = int(action.planned_start_time)
                action_end = int(action.planned_end_time)
                if action_end <= action_start:
                    violations.append(
                        _violation(
                            "invalid_charging_interval",
                            robot_ids=[robot_id],
                            charger_id=action.charger_id,
                            planned_start_time=action_start,
                            planned_end_time=action_end,
                        )
                    )
                    continue
                if action.charging_position is None:
                    violations.append(
                        _violation(
                            "charging_position_missing",
                            robot_ids=[robot_id],
                        )
                    )
                    continue
                location = (
                    int(action.charging_position.x),
                    int(action.charging_position.y),
                )
                if location not in charging_cells:
                    violations.append(
                        _violation(
                            "charging_resource_not_registered_on_map",
                            robot_ids=[robot_id],
                            location={"x": location[0], "y": location[1]},
                        )
                    )
                resolved_charger: Charger | None = None
                if action.charger_id is not None:
                    matching = chargers_by_id.get(
                        str(action.charger_id),
                        [],
                    )
                    if not matching:
                        violations.append(
                            _violation(
                                "charging_resource_id_missing",
                                robot_ids=[robot_id],
                                charger_id=action.charger_id,
                            )
                        )
                    elif len(matching) > 1:
                        violations.append(
                            _violation(
                                "charging_resource_duplicate_id",
                                robot_ids=[robot_id],
                                charger_id=action.charger_id,
                            )
                        )
                    else:
                        resolved_charger = matching[0]
                        if (
                            int(resolved_charger.position.x),
                            int(resolved_charger.position.y),
                        ) != location:
                            violations.append(
                                _violation(
                                    "charging_resource_identity_mismatch",
                                    robot_ids=[robot_id],
                                    charger_id=action.charger_id,
                                    location={
                                        "x": location[0],
                                        "y": location[1],
                                    },
                                )
                            )
                            resolved_charger = None
                else:
                    matching = chargers_by_position.get(location, [])
                    if len(matching) == 1:
                        resolved_charger = matching[0]
                    elif not matching:
                        # A map-level charging zone is only geometry.  Runtime
                        # energy can be credited only to an actual registered
                        # charger with a physical rate.
                        violations.append(
                            _violation(
                                "charging_resource_missing",
                                robot_ids=[robot_id],
                                location={
                                    "x": location[0],
                                    "y": location[1],
                                },
                            )
                        )
                    elif len(matching) > 1:
                        violations.append(
                            _violation(
                                "charging_resource_identity_ambiguous",
                                robot_ids=[robot_id],
                                location={
                                    "x": location[0],
                                    "y": location[1],
                                },
                                matching_charger_ids=sorted(
                                    str(item.charger_id)
                                    for item in matching
                                ),
                            )
                        )
                if resolved_charger is not None:
                    if location not in charging_cells:
                        # Identity resolution alone is not enough: execution
                        # geometry must declare the physical charging zone.
                        resolved_charger = None
                    elif (
                        ChargerStatus(resolved_charger.status)
                        == ChargerStatus.AVAILABLE
                    ):
                        resolved_charger_id = str(
                            resolved_charger.charger_id
                        )
                        charger_id_capacities[resolved_charger_id] = (
                            physical_charger_capacity_for(
                                warehouse_map.metadata,
                                location,
                                1,
                            )
                        )
                        for time_step in range(
                            max(current_time + 1, action_start),
                            action_end,
                        ):
                            charger_id_occupancy[
                                (resolved_charger_id, time_step)
                            ].append((robot_id, action_index))
                if resolved_charger is not None:
                    if (
                        ChargerStatus(resolved_charger.status)
                        != ChargerStatus.AVAILABLE
                    ):
                        violations.append(
                            _violation(
                                "charging_resource_status_unavailable",
                                robot_ids=[robot_id],
                                charger_id=resolved_charger.charger_id,
                                charger_status=str(
                                    resolved_charger.status
                                ),
                            )
                        )
                    else:
                        try:
                            required_steps = required_charging_steps(
                                action.battery_before,
                                action.battery_after,
                                resolved_charger.charging_rate,
                            )
                        except ValueError as exc:
                            violations.append(
                                _violation(
                                    str(exc),
                                    robot_ids=[robot_id],
                                    charger_id=(
                                        resolved_charger.charger_id
                                    ),
                                )
                            )
                        else:
                            duration = (
                                int(action.planned_end_time)
                                - int(action.planned_start_time)
                            )
                            if required_steps == 0:
                                violations.append(
                                    _violation(
                                        "charging_zero_gain",
                                        robot_ids=[robot_id],
                                        charger_id=(
                                            resolved_charger.charger_id
                                        ),
                                    )
                                )
                            elif duration < required_steps:
                                violations.append(
                                    _violation(
                                        "charging_duration_insufficient",
                                        robot_ids=[robot_id],
                                        charger_id=(
                                            resolved_charger.charger_id
                                        ),
                                        planned_steps=duration,
                                        required_steps=required_steps,
                                    )
                                )
                            charging_rates[id(action)] = float(
                                resolved_charger.charging_rate
                            )
                missing_times = [
                    time_step
                    for time_step in range(
                        max(current_time + 1, int(action.planned_start_time)),
                        int(action.planned_end_time),
                    )
                    if _position_at_time(
                        path_by_time,
                        (
                            int(runtime_robot.position.x),
                            int(runtime_robot.position.y),
                        ),
                        current_time,
                        time_step,
                    )
                    != location
                ]
                if missing_times:
                    violations.append(
                        _violation(
                            "charging_path_not_preserved",
                            robot_ids=[robot_id],
                            location={"x": location[0], "y": location[1]},
                            first_missing_time=missing_times[0],
                            missing_sample_count=len(missing_times),
                        )
                    )

            battery = float(runtime_robot.battery)
            previous_position = (
                int(runtime_robot.position.x),
                int(runtime_robot.position.y),
            )
            actions_by_time: dict[int, list[Any]] = defaultdict(list)
            for action in actions:
                if int(action.planned_end_time) <= int(
                    action.planned_start_time
                ):
                    continue
                for time_step in range(
                    max(current_time + 1, int(action.planned_start_time)),
                    int(action.planned_end_time),
                ):
                    actions_by_time[time_step].append(action)
            checked_charge_starts: set[int] = set()
            energy_horizon = max(
                [
                    int(current_time),
                    *path_by_time.keys(),
                    *(
                        int(action.planned_end_time) - 1
                        for action in actions
                        if int(action.planned_end_time)
                        > max(
                            int(current_time) + 1,
                            int(action.planned_start_time),
                        )
                    ),
                ]
            )
            for time_step in range(
                int(current_time) + 1,
                int(energy_horizon) + 1,
            ):
                position = path_by_time.get(time_step, previous_position)
                distance = abs(position[0] - previous_position[0]) + abs(
                    position[1] - previous_position[1]
                )
                active_actions = actions_by_time.get(time_step, [])
                action = (
                    active_actions[0]
                    if len(active_actions) == 1
                    else None
                )
                if action is not None:
                    if distance > 0:
                        violations.append(
                            _violation(
                                "charging_motion_overlap",
                                robot_ids=[robot_id],
                                time_step=time_step,
                                distance=distance,
                            )
                        )
                    action_start = int(action.planned_start_time)
                    if action_start not in checked_charge_starts:
                        checked_charge_starts.add(action_start)
                        if (
                            action_start > int(current_time)
                            and abs(battery - float(action.battery_before)) > 0.25
                        ):
                            violations.append(
                                _violation(
                                    "charging_battery_before_mismatch",
                                    robot_ids=[robot_id],
                                    time_step=time_step,
                                    observed_battery_before=round(battery, 4),
                                    declared_battery_before=round(
                                        float(action.battery_before),
                                        4,
                                    ),
                                )
                            )
                    charging_rate = charging_rates.get(id(action))
                    if charging_rate is not None:
                        try:
                            battery = min(
                                100.0,
                                battery
                                + charging_step_gain(
                                    battery,
                                    action.battery_after,
                                    charging_rate,
                                ),
                            )
                        except ValueError as exc:
                            violations.append(
                                _violation(
                                    str(exc),
                                    robot_ids=[robot_id],
                                    time_step=time_step,
                                )
                            )
                            break
                elif not active_actions:
                    if distance > 0:
                        battery -= (
                            distance * movement_energy_rate_per_edge
                        )
                    else:
                        battery -= idle_energy_rate_per_step
                if battery < -1e-6:
                    violations.append(
                        _violation(
                            "energy_execution_infeasible",
                            robot_ids=[robot_id],
                            time_step=time_step,
                            predicted_battery=round(battery, 4),
                        )
                    )
                    break
                previous_position = position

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
                    _violation(
                        "charging_resource_id_capacity_conflict",
                        robot_ids=sorted(
                            {robot_id for robot_id, _ in bindings}
                        ),
                        charger_id=charger_id,
                        start_time=start_time,
                        end_time=end_time,
                        capacity=charger_id_capacities.get(charger_id, 1),
                        occupancy=len(bindings),
                        action_bindings=[
                            {
                                "robot_id": robot_id,
                                "action_index": action_index,
                            }
                            for robot_id, action_index in bindings
                        ],
                    )
                )

    @staticmethod
    def _build_occupancy(
        grouped: dict[str, list[ScheduleAssignment]],
        terminal_egresses: dict[str, Any],
        robot_schedules: list[RobotTaskSequence],
        runtime_store: RuntimeStateStore,
        current_time: int,
        *,
        terminal_dwell_steps: int,
    ) -> tuple[
        dict[tuple[tuple[int, int], int], list[str]],
        list[tuple[str, int, tuple[int, int], tuple[int, int]]],
        int,
    ]:
        occupancy: dict[tuple[tuple[int, int], int], list[str]] = defaultdict(list)
        movements: list[tuple[str, int, tuple[int, int], tuple[int, int]]] = []
        schedules_by_robot: dict[str, list[RobotTaskSequence]] = defaultdict(list)
        for schedule in robot_schedules:
            schedules_by_robot[schedule.robot_id].append(schedule)
        horizon = max(
            [
                current_time,
                *(
                step.t
                for assignments in grouped.values()
                for assignment in assignments
                if assignment.path is not None
                for step in assignment.path.path
                if step.t > current_time
                ),
                *(
                    step.t
                    for egress in terminal_egresses.values()
                    for step in egress.path.path
                    if step.t > current_time
                ),
                *(
                    int(egress.hold_until)
                    for egress in terminal_egresses.values()
                    if egress.hold_until is not None
                ),
                *(
                    int(step.t)
                    for schedule in robot_schedules
                    for step in schedule.route
                    if int(step.t) > int(current_time)
                ),
                *(
                    int(action.planned_end_time) - 1
                    for schedule in robot_schedules
                    for action in schedule.charging_actions
                    if int(action.planned_end_time) > int(current_time) + 1
                ),
            ],
        ) + terminal_dwell_steps
        for robot_id, runtime_robot in runtime_store.robots.items():
            ordered = sorted(
                grouped.get(robot_id, []),
                key=lambda item: (_assignment_start(item), _assignment_end(item), item.task_id),
            )
            timeline: dict[int, tuple[int, int]] = {
                current_time: (runtime_robot.position.x, runtime_robot.position.y)
            }
            for assignment in ordered:
                if assignment.path is None:
                    continue
                for step in assignment.path.path:
                    if step.t > current_time:
                        timeline[step.t] = (step.position.x, step.position.y)
            egress = terminal_egresses.get(robot_id)
            if egress is not None:
                for step in egress.path.path:
                    if step.t > current_time:
                        timeline[int(step.t)] = (
                            int(step.position.x),
                            int(step.position.y),
                        )
            for schedule in schedules_by_robot.get(robot_id, []):
                for step in schedule.route:
                    if int(step.t) > int(current_time):
                        timeline[int(step.t)] = (
                            int(step.position.x),
                            int(step.position.y),
                        )
            if timeline:
                final_time = max(timeline)
                final_position = timeline[final_time]
                terminal_end = horizon
                for time_step in range(final_time + 1, terminal_end + 1):
                    timeline[time_step] = final_position
                ordered_times = sorted(timeline)
                # Fill a robot's idle gaps at its last known cell.
                cursor_position = timeline[ordered_times[0]]
                cursor_time = ordered_times[0]
                completed: dict[int, tuple[int, int]] = {}
                for time_step in ordered_times:
                    for gap_time in range(cursor_time, time_step):
                        completed.setdefault(gap_time, cursor_position)
                    cursor_position = timeline[time_step]
                    cursor_time = time_step
                    completed[time_step] = cursor_position
                timeline = completed
            for time_step, position in sorted(timeline.items()):
                occupancy[(position, time_step)].append(robot_id)
            for time_step in sorted(timeline):
                if time_step - 1 not in timeline:
                    continue
                movements.append((robot_id, time_step, timeline[time_step - 1], timeline[time_step]))
        return occupancy, movements, horizon


def _resource_capacity_map(
    warehouse_map: WarehouseMap,
    chargers: list[Charger],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], str]]:
    return resource_capacity_map(warehouse_map, chargers)


def _preserved_charger_id_reservations(
    plan: SchedulePlan,
    chargers: list[Charger],
    *,
    affected_task_ids: set[str],
    replanned_robot_ids: set[str],
    current_time: int,
) -> dict[tuple[str, int], set[str]]:
    """Reserve physical charger service retained by a local replan.

    Cell occupancy remains in ``ReservationTable`` and follows map-level
    spatial capacity.  This second calendar is intentionally keyed by the
    concrete charger identity, so two co-located chargers remain independent
    while one retained charger cannot be double-booked by a local suffix.
    """

    chargers_by_id: dict[str, list[Charger]] = defaultdict(list)
    chargers_by_position: dict[tuple[int, int], list[Charger]] = defaultdict(
        list
    )
    for charger in chargers:
        chargers_by_id[str(charger.charger_id)].append(charger)
        chargers_by_position[
            (int(charger.position.x), int(charger.position.y))
        ].append(charger)

    bindings = (
        plan.metrics.get("charging_action_task_bindings", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if not isinstance(bindings, dict):
        bindings = {}
    result: dict[tuple[str, int], set[str]] = defaultdict(set)
    for schedule in plan.robot_schedules:
        binding_targets: dict[int, str] = {}
        rows = bindings.get(schedule.robot_id, [])
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                try:
                    binding_targets[int(row.get("action_index"))] = str(
                        row.get("task_id")
                    )
                except (TypeError, ValueError):
                    continue
        for action_index, action in enumerate(schedule.charging_actions):
            action_end = int(action.planned_end_time)
            if action_end <= int(current_time) + 1:
                continue
            target = str(action.anchor_task_id or "").strip() or (
                binding_targets.get(action_index)
            )
            if (
                schedule.robot_id in replanned_robot_ids
                and target in affected_task_ids
            ):
                continue

            resolved_id: str | None = None
            if action.charger_id is not None:
                matching = chargers_by_id.get(str(action.charger_id), [])
                if len(matching) == 1 and (
                    action.charging_position is None
                    or matching[0].position == action.charging_position
                ):
                    resolved_id = str(matching[0].charger_id)
            elif action.charging_position is not None:
                location = (
                    int(action.charging_position.x),
                    int(action.charging_position.y),
                )
                matching = chargers_by_position.get(location, [])
                if len(matching) == 1:
                    resolved_id = str(matching[0].charger_id)
            if resolved_id is None:
                continue

            for time_step in range(
                max(int(current_time) + 1, int(action.planned_start_time)),
                action_end,
            ):
                result[(resolved_id, time_step)].add(schedule.robot_id)
    return {key: set(robot_ids) for key, robot_ids in result.items()}


def _narrow_aisle_capacity_violations(
    occupancy: dict[tuple[tuple[int, int], int], list[str]],
    warehouse_map: WarehouseMap,
) -> list[dict[str, Any]]:
    """Return interval-level logical aisle capacity violations."""

    raw_capacities = warehouse_map.metadata.get(
        "narrow_aisle_capacities",
        {},
    )
    if not isinstance(raw_capacities, dict):
        raw_capacities = {}
    violations: list[dict[str, Any]] = []
    for aisle_index, positions in enumerate(warehouse_map.narrow_aisles):
        cells = {(int(position.x), int(position.y)) for position in positions}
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

        by_time: dict[int, dict[str, Any]] = {}
        for (position, time_step), robot_ids in occupancy.items():
            if position not in cells:
                continue
            sample = by_time.setdefault(
                int(time_step),
                {"robot_ids": set(), "positions": set()},
            )
            sample["robot_ids"].update(robot_ids)
            sample["positions"].add(position)

        overflow = {
            time_step: sample
            for time_step, sample in by_time.items()
            if len(sample["robot_ids"]) > capacity
        }
        grouped: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for time_step, sample in overflow.items():
            grouped[tuple(sorted(sample["robot_ids"]))].append(time_step)

        for robot_ids, raw_times in sorted(grouped.items()):
            times = sorted(raw_times)
            if not times:
                continue
            start = previous = times[0]
            for index in range(1, len(times) + 1):
                current = times[index] if index < len(times) else None
                if current is not None and current == previous + 1:
                    previous = current
                    continue
                interval_times = range(start, previous + 1)
                occupied_positions = sorted(
                    {
                        position
                        for time_step in interval_times
                        for position in overflow[time_step]["positions"]
                    }
                )
                violations.append(
                    _violation(
                        "narrow_aisle_capacity_conflict",
                        time_step=start,
                        robot_ids=list(robot_ids),
                        aisle_id=f"narrow_aisle_{aisle_index}",
                        aisle_index=aisle_index,
                        capacity=capacity,
                        observed_occupancy=len(robot_ids),
                        start_time=start,
                        end_time=previous,
                        sample_count=previous - start + 1,
                        occupied_positions=[
                            {"x": position[0], "y": position[1]}
                            for position in occupied_positions
                        ],
                    )
                )
                if current is not None:
                    start = previous = current
    return violations


def _position_at_time(
    path_by_time: dict[int, tuple[int, int]],
    observed_position: tuple[int, int],
    current_time: int,
    target_time: int,
) -> tuple[int, int]:
    """Return the last known position, including implicit idle gaps."""

    position = observed_position
    for time_step in sorted(path_by_time):
        if time_step <= current_time:
            continue
        if time_step > target_time:
            break
        position = path_by_time[time_step]
    return position


def _merge_charger_capacity_samples(
    samples: list[tuple[int, tuple[tuple[str, int], ...]]],
) -> list[tuple[int, int, tuple[tuple[str, int], ...]]]:
    """Merge adjacent per-ID overload samples into stable intervals."""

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


def _runtime_task_completed(runtime_store: RuntimeStateStore, task_id: str) -> bool:
    task = runtime_store.get_task(task_id)
    return bool(task is not None and (task.delivery_done or task.status == TaskStatus.COMPLETED))


def _assignment_start(assignment: ScheduleAssignment) -> int:
    if assignment.path is not None and assignment.path.path:
        return min(step.t for step in assignment.path.path)
    return int(assignment.planned_start_time or 0)


def _assignment_end(assignment: ScheduleAssignment) -> int:
    if assignment.path is not None and assignment.path.path:
        return max(step.t for step in assignment.path.path)
    return int(assignment.planned_end_time or assignment.planned_start_time or 0)


def _first_position(assignment: ScheduleAssignment) -> tuple[int, int] | None:
    if assignment.path is None or not assignment.path.path:
        return None
    step = min(assignment.path.path, key=lambda item: item.t)
    return (step.position.x, step.position.y)


def _last_position(assignment: ScheduleAssignment) -> tuple[int, int] | None:
    if assignment.path is None or not assignment.path.path:
        return None
    step = max(assignment.path.path, key=lambda item: item.t)
    return (step.position.x, step.position.y)


def _calendar_interval(assignment: ScheduleAssignment) -> RobotCalendarInterval:
    return RobotCalendarInterval(
        robot_id=assignment.robot_id,
        task_id=assignment.task_id,
        start_time=_assignment_start(assignment),
        end_time=_assignment_end(assignment),
        start_position=_first_position(assignment),
        end_position=_last_position(assignment),
    )


def _violation(code: str, **evidence: Any) -> dict[str, Any]:
    return {"code": code, **evidence}
