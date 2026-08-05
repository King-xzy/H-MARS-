"""Prioritized MAPF planner for H-MARS schedule assignments."""

from __future__ import annotations

from copy import deepcopy

from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    required_charging_steps,
)
from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner
from hmars.core.enums import ChargerStatus
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import (
    Charger,
    ChargingAction,
    PathStep,
    Position,
    Robot,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TerminalEgressPlan,
    WarehouseMap,
)
from hmars.core.plan_fingerprints import stamp_plan_fingerprints
from hmars.core.resource_capacity import (
    physical_charger_capacity_for,
    resource_capacity_map,
)


class PrioritizedMAPFPlanner:
    """Plan paths sequentially by task priority and reserve each path."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        max_time: int = 200,
        allow_wait: bool = True,
        reservation_table: ReservationTable | None = None,
        robot_available_time: dict[str, int] | None = None,
        start_time_floor: int = 0,
        movement_energy_rate_per_edge: float = 0.2,
        terminal_dwell_steps: int = 2,
        chargers: list[Charger] | None = None,
        charger_id_reservations: dict[tuple[str, int], set[str]] | None = None,
    ):
        """Create a prioritized MAPF planner."""

        self.warehouse_map = warehouse_map
        self.max_time = max_time
        self.allow_wait = allow_wait
        self.initial_reservation_table = reservation_table.clone() if reservation_table is not None else None
        self.initial_robot_available_time = dict(robot_available_time or {})
        self.initial_charger_id_reservations = {
            (str(charger_id), int(time_step)): {
                str(robot_id) for robot_id in robot_ids
            }
            for (charger_id, time_step), robot_ids in (
                charger_id_reservations or {}
            ).items()
        }
        self.start_time_floor = max(0, int(start_time_floor))
        self.movement_energy_rate_per_edge = max(
            0.0,
            float(movement_energy_rate_per_edge),
        )
        self.terminal_dwell_steps = max(0, int(terminal_dwell_steps))
        # ``None`` preserves legacy callers whose charging intervals were
        # already declared.  An explicit list, including an empty list, is an
        # authoritative physical-resource registry and therefore must not be
        # conflated with legacy absence.
        self.chargers = (
            None
            if chargers is None
            else tuple(deepcopy(chargers))
        )

    def plan_for_assignments(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
    ) -> SchedulePlan:
        """Return a copy of the plan with RobotPath values filled when possible."""

        planned_plan = deepcopy(plan)
        robots_by_id = {robot.robot_id: deepcopy(robot) for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        terminal_parking_targets = _terminal_parking_targets(
            self.warehouse_map,
            robots,
            tasks,
        )
        robot_available_time = {
            robot.robot_id: max(
                self.start_time_floor,
                int(self.initial_robot_available_time.get(robot.robot_id, self.start_time_floor)),
            )
            for robot in robots
        }
        reservation_table = (
            self.initial_reservation_table.clone()
            if self.initial_reservation_table is not None
            else ReservationTable()
        )
        capacities = self._planning_resource_capacities()
        for (x, y), capacity in capacities.items():
            reservation_table.set_vertex_capacity(
                Position(x=x, y=y),
                capacity,
            )
        reservation_table.configure_narrow_aisles(self.warehouse_map)
        # Spatial reservations and physical service reservations are separate.
        # Two co-located charger identities may serve concurrently, while the
        # same physical identity may not be double-booked beyond its own
        # explicitly configured capacity.
        charger_reservations: dict[tuple[str, int], set[str]] = {
            key: set(robot_ids)
            for key, robot_ids in self.initial_charger_id_reservations.items()
        }
        initial_charger_reservation_slot_count = sum(
            len(robot_ids) for robot_ids in charger_reservations.values()
        )
        stationary_horizon = self._stationary_reservation_horizon(
            planned_plan,
            robots,
        )
        original_start_times = {
            assignment.task_id: int(assignment.planned_start_time or 0)
            for assignment in planned_plan.assignments
        }
        ordered_assignments = self.get_planning_order(
            planned_plan.assignments,
            tasks_by_id,
        )
        next_start_by_task, first_start_by_robot = self._task_time_boundaries(
            planned_plan,
            original_start_times,
            ordered_assignments,
        )
        stationary_holds: dict[str, tuple[Position, int, int]] = {}
        released_base_future: set[str] = set()
        for robot in robots:
            hold_start = robot_available_time[robot.robot_id]
            hold_position = deepcopy(robot.position)
            hold_end = first_start_by_robot.get(
                robot.robot_id,
                stationary_horizon,
            )
            reservation_table.reserve_stationary_interval(
                robot.robot_id,
                hold_position,
                hold_start,
                hold_end,
            )
            stationary_holds[robot.robot_id] = (
                hold_position,
                hold_start,
                hold_end,
            )
        planned_count = 0
        failed_count = 0
        total_distance = 0.0
        total_task_distance = 0.0
        max_path_time = 0
        max_task_path_time = 0
        task_service_start_times: dict[str, int] = {}
        task_service_end_times: dict[str, int] = {}
        post_service_egress_count = 0
        post_service_egress_distance = 0
        post_service_egress_time = 0
        terminal_egress_by_robot: dict[str, TerminalEgressPlan] = {}
        terminal_egress_failures: list[dict[str, object]] = []

        # A copied plan may already carry a terminal suffix from an earlier
        # planning round.  It is derived evidence and must never survive a
        # fresh MAPF pass unless it is rebuilt against the new assignments.
        for schedule in planned_plan.robot_schedules:
            schedule.terminal_egress = None

        charging_by_task, orphaned_charging_count, charging_bindings = self._bind_charging_actions(
            planned_plan
        )
        assignments_by_id = {assignment.task_id: assignment for assignment in planned_plan.assignments}
        for ordered_assignment in ordered_assignments:
            assignment = assignments_by_id[ordered_assignment.task_id]
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None or task is None:
                planned_plan.violations.append(f"path_planning_missing_entity:{assignment.task_id}:{assignment.robot_id}")
                failed_count += 1
                continue
            try:
                prefix_steps: list[PathStep] = []
                for action in charging_by_task.get(assignment.task_id, []):
                    if robot.robot_id not in released_base_future:
                        reservation_table.release_robot_future(
                            robot.robot_id,
                            robot_available_time.get(robot.robot_id, self.start_time_floor),
                        )
                        released_base_future.add(robot.robot_id)
                    self._release_stationary_hold(
                        reservation_table,
                        stationary_holds,
                        robot.robot_id,
                    )
                    action_prefix = self._plan_charging_prefix(
                        robot=robot,
                        action=action,
                        reservation_table=reservation_table,
                        available_time=robot_available_time.get(robot.robot_id, 0),
                        planned_plan=planned_plan,
                        charger_reservations=charger_reservations,
                    )
                    prefix_steps = _merge_steps(prefix_steps, action_prefix)
                    robot.position = deepcopy(action.charging_position)
                    robot.battery = min(100.0, float(action.battery_after))
                    robot_available_time[robot.robot_id] = action.planned_end_time

                planner = TimeExpandedAStarPlanner(
                    self.warehouse_map,
                    reservation_table=reservation_table,
                    max_time=self.max_time,
                    allow_wait=self.allow_wait,
                )
                start_time = max(
                    robot_available_time.get(robot.robot_id, 0),
                    original_start_times.get(assignment.task_id, 0),
                )
                if robot.robot_id not in released_base_future:
                    # A runtime reservation context contains the robot's old
                    # retained terminal suffix.  The new physical trajectory
                    # replaces that suffix only from its actual departure;
                    # pre-departure occupancy remains authoritative.
                    reservation_table.release_robot_future(
                        robot.robot_id,
                        start_time,
                    )
                    released_base_future.add(robot.robot_id)
                if prefix_steps:
                    gap_start = prefix_steps[-1].t + 1
                    for time_step in range(gap_start, start_time + 1):
                        step = PathStep(
                            t=time_step,
                            position=deepcopy(robot.position),
                        )
                        prefix_steps.append(step)
                        reservation_table.reserve_vertex(
                            robot.robot_id,
                            step.position,
                            step.t,
                        )
                self._release_stationary_hold(
                    reservation_table,
                    stationary_holds,
                    robot.robot_id,
                    release_from=start_time,
                )
                next_start = next_start_by_task.get(assignment.task_id)
                task_path = planner.plan_task_path(
                    robot,
                    task,
                    start_time=start_time,
                    goal_hold_until=(
                        max(start_time, int(next_start))
                        if next_start is not None
                        else None
                    ),
                    goal_hold_steps=0,
                )
                service_end_time = (
                    task_path.path[-1].t if task_path.path else start_time
                )
                terminal_egress: TerminalEgressPlan | None = None
                if next_start is None:
                    parking_target = terminal_parking_targets.get(robot.robot_id)
                    home_position = (
                        parking_target[1]
                        if parking_target is not None
                        else None
                    )
                    try:
                        if home_position is None:
                            raise PathPlanningError(
                                f"No terminal parking bay for {robot.robot_id}"
                            )
                        egress_planner = TimeExpandedAStarPlanner(
                            self.warehouse_map,
                            reservation_table=reservation_table,
                            max_time=self.max_time,
                            allow_wait=self.allow_wait,
                        )
                        egress_steps = egress_planner.plan_positions(
                            robot.robot_id,
                            task.delivery_location,
                            home_position,
                            start_time=service_end_time,
                            goal_not_before=service_end_time + 1,
                            goal_hold_until=stationary_horizon,
                        )
                        # ``plan_positions`` includes the task-delivery sample
                        # at ``service_end_time``.  The typed terminal segment
                        # starts one tick later, so the shared boundary sample
                        # intentionally remains only in the assignment path.
                        egress_path_steps = [
                            deepcopy(step) for step in egress_steps[1:]
                        ]
                        movement_edges = _movement_distance(egress_steps)
                        egress_path = RobotPath(
                            robot_id=robot.robot_id,
                            path=egress_path_steps,
                            distance=float(movement_edges),
                            estimated_time=max(
                                0,
                                egress_steps[-1].t - service_end_time,
                            ),
                            congestion_risk=_congestion_risk(
                                egress_path_steps,
                                self.warehouse_map,
                            ),
                        )
                        terminal_egress = TerminalEgressPlan(
                            egress_id=(
                                f"egress-{robot.robot_id}-{assignment.task_id}"
                            ),
                            robot_id=robot.robot_id,
                            after_task_id=assignment.task_id,
                            planned_start_time=service_end_time + 1,
                            planned_end_time=egress_steps[-1].t,
                            path=egress_path,
                            destination_id=parking_target[0],
                            destination_position=deepcopy(home_position),
                            hold_until=max(
                                stationary_horizon,
                                egress_steps[-1].t,
                            ),
                            expected_movement_edges=movement_edges,
                            expected_energy_consumption=round(
                                movement_edges
                                * self.movement_energy_rate_per_edge,
                                4,
                            ),
                            selection_source=parking_target[2],
                            provenance={
                                "terminal_semantics_version": 1,
                                "planner": "prioritized_mapf",
                                "task_service_end_time": service_end_time,
                                "parking_selection": "boundary_first_nearest",
                            },
                        )
                        post_service_egress_count += 1
                        post_service_egress_distance += movement_edges
                        post_service_egress_time += max(
                            0,
                            terminal_egress.planned_end_time
                            - service_end_time,
                        )
                    except PathPlanningError as exc:
                        terminal_egress_failures.append(
                            {
                                "robot_id": robot.robot_id,
                                "after_task_id": assignment.task_id,
                                "reason": str(exc),
                            }
                        )
                        planned_plan.violations.append(
                            "terminal_egress_planning_failed:"
                            f"{assignment.task_id}:{assignment.robot_id}:{exc}"
                        )
            except PathPlanningError as exc:
                self._set_stationary_hold(
                    reservation_table,
                    stationary_holds,
                    assignment.robot_id,
                    robot.position,
                    robot_available_time.get(robot.robot_id, self.start_time_floor),
                    stationary_horizon,
                )
                planned_plan.violations.append(f"path_planning_failed:{assignment.task_id}:{assignment.robot_id}:{exc}")
                failed_count += 1
                continue
            combined_steps = _merge_steps(prefix_steps, task_path.path)
            robot_path = RobotPath(
                robot_id=robot.robot_id,
                path=combined_steps,
                distance=float(_movement_distance(combined_steps)),
                estimated_time=(
                    combined_steps[-1].t - combined_steps[0].t
                    if combined_steps
                    else 0
                ),
                congestion_risk=task_path.congestion_risk,
            )
            assignment.path = robot_path
            task_service_start_times[assignment.task_id] = (
                task_path.path[0].t if task_path.path else start_time
            )
            task_service_end_times[assignment.task_id] = service_end_time
            assignment.planned_start_time = (
                robot_path.path[0].t if robot_path.path else start_time
            )
            assignment.planned_end_time = (
                robot_path.path[-1].t if robot_path.path else start_time
            )
            reservation_table.reserve_path(robot_path)
            robot.position = deepcopy(robot_path.path[-1].position)
            robot.battery = max(
                -1.0,
                float(robot.battery)
                - _movement_distance(task_path.path)
                * self.movement_energy_rate_per_edge,
            )
            # The final path step belongs to the finishing assignment.  Starting
            # the next task at the same timestamp creates two executable
            # assignments for one robot and lets the execution loop overwrite
            # state according to list order.  The one-tick hand-off keeps the
            # robot calendar unambiguous while preserving spatial continuity.
            robot_available_time[robot.robot_id] = assignment.planned_end_time + 1
            next_start = next_start_by_task.get(assignment.task_id)
            if terminal_egress is not None:
                reservation_table.reserve_continuation(
                    robot_id=robot.robot_id,
                    origin=robot_path.path[-1].position,
                    origin_time=assignment.planned_end_time,
                    continuation=terminal_egress.path,
                )
                terminal_egress_by_robot[robot.robot_id] = terminal_egress
                robot.position = deepcopy(terminal_egress.destination_position)
                robot.battery = max(
                    -1.0,
                    float(robot.battery)
                    - float(terminal_egress.expected_movement_edges)
                    * self.movement_energy_rate_per_edge,
                )
                robot_available_time[robot.robot_id] = (
                    terminal_egress.planned_end_time + 1
                )
                hold_end = int(
                    terminal_egress.hold_until
                    if terminal_egress.hold_until is not None
                    else terminal_egress.planned_end_time
                )
            else:
                hold_end = (
                    max(robot_available_time[robot.robot_id], int(next_start))
                    if next_start is not None
                    else stationary_horizon
                )
            self._set_stationary_hold(
                reservation_table,
                stationary_holds,
                robot.robot_id,
                robot.position,
                robot_available_time[robot.robot_id],
                hold_end,
            )
            planned_count += 1
            total_task_distance += robot_path.distance
            execution_distance = robot_path.distance + (
                float(terminal_egress.expected_movement_edges)
                if terminal_egress is not None
                else 0.0
            )
            total_distance += execution_distance
            max_task_path_time = max(
                max_task_path_time,
                robot_path.estimated_time,
            )
            max_path_time = max(
                max_path_time,
                (
                    terminal_egress.planned_end_time
                    - assignment.planned_start_time
                    if terminal_egress is not None
                    and assignment.planned_start_time is not None
                    else robot_path.estimated_time
                ),
            )

        planned_plan.metrics["task_service_end_times"] = task_service_end_times
        self._attach_terminal_egress(
            planned_plan,
            terminal_egress_by_robot,
        )
        self._synchronize_global_schedule(planned_plan)

        planned_plan.metrics.update(
            {
                "planner_name": "prioritized_mapf",
                "path_planned_count": planned_count,
                "path_failed_count": failed_count,
                "total_path_distance": round(total_distance, 4),
                "total_task_path_distance": round(total_task_distance, 4),
                "total_execution_distance": round(total_distance, 4),
                "max_path_time": max_path_time,
                "max_task_path_time": max_task_path_time,
                "charging_actions_bound_to_assignments": sum(
                    len(actions) for actions in charging_by_task.values()
                ),
                "orphaned_charging_actions_removed": orphaned_charging_count,
                "charging_action_task_bindings": charging_bindings,
                "initial_physical_charger_reservation_slot_count": (
                    initial_charger_reservation_slot_count
                ),
                "shared_resource_capacity_count": len(capacities),
                "stationary_reservation_horizon": stationary_horizon,
                "initial_stationary_hold_count": len(robots),
                "stationary_hold_semantics": (
                    "physical_occupancy_until_next_movement_or_planning_horizon"
                ),
                "movement_energy_rate_per_edge": self.movement_energy_rate_per_edge,
                "task_service_start_times": task_service_start_times,
                "task_service_end_times": task_service_end_times,
                "post_service_egress_count": post_service_egress_count,
                "post_service_egress_distance": post_service_egress_distance,
                "post_service_egress_time": post_service_egress_time,
                "terminal_egress_contract_version": 1,
                "terminal_egress_required": True,
                "terminal_egress_required_robot_ids": sorted(
                    {
                        assignment.robot_id
                        for assignment in planned_plan.assignments
                    }
                ),
                "terminal_egress_planned_robot_ids": sorted(
                    terminal_egress_by_robot
                ),
                "terminal_egress_failed_count": len(
                    terminal_egress_failures
                ),
                "terminal_egress_failures": terminal_egress_failures,
                "post_service_egress_semantics": (
                    "typed_segment_after_delivery_then_reserved_parking_hold"
                ),
                "terminal_parking_positions": {
                    robot_id: target[1].model_dump(mode="json")
                    for robot_id, target in terminal_parking_targets.items()
                },
                "terminal_parking_ids": {
                    robot_id: target[0]
                    for robot_id, target in terminal_parking_targets.items()
                },
                "terminal_parking_selection_sources": {
                    robot_id: target[2]
                    for robot_id, target in terminal_parking_targets.items()
                },
            }
        )
        planned_plan.explanation = (
            f"{planned_plan.explanation} Prioritized MAPF planned {planned_count} paths "
            f"and failed {failed_count} assignments using sequential reservations."
        ).strip()
        return stamp_plan_fingerprints(planned_plan)

    def _planning_resource_capacities(self) -> dict[tuple[int, int], int]:
        """Resolve shared-cell capacity from authoritative physical chargers."""

        capacities, _ = resource_capacity_map(
            self.warehouse_map,
            self.chargers or (),
            defaults={"charging_zone": 1, "charger": 1},
        )
        return capacities

    @staticmethod
    def _bind_charging_actions(
        plan: SchedulePlan,
    ) -> tuple[
        dict[str, list[ChargingAction]],
        int,
        dict[str, list[dict[str, object]]],
    ]:
        """Bind each planned charge to one task on the same robot.

        New actions carry an authoritative ``anchor_task_id``.  A missing or
        robot-mismatched explicit anchor fails closed and is never rebound by
        time.  Legacy actions without an anchor retain the historical metrics,
        time-boundary, then task-sequence fallback for artifact compatibility.
        """

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(
                assignment
            )
        by_task: dict[str, list[ChargingAction]] = {}
        bindings: dict[str, list[dict[str, object]]] = {}
        prior_bindings = (
            plan.metrics.get("charging_action_task_bindings", {})
            if isinstance(plan.metrics, dict)
            else {}
        )
        if not isinstance(prior_bindings, dict):
            prior_bindings = {}
        orphaned = 0
        for schedule in plan.robot_schedules:
            assignments = sorted(
                assignments_by_robot.get(schedule.robot_id, []),
                key=lambda item: (item.planned_start_time or 0, item.task_id),
            )
            retained: list[ChargingAction] = []
            actions = sorted(
                schedule.charging_actions,
                key=lambda item: (
                    item.planned_start_time,
                    item.planned_end_time,
                ),
            )
            robot_prior = prior_bindings.get(schedule.robot_id, [])
            if not isinstance(robot_prior, list):
                robot_prior = []
            assignments_by_id = {
                assignment.task_id: assignment for assignment in assignments
            }
            sequence = [
                task_id
                for task_id in schedule.task_sequence
                if task_id in assignments_by_id
            ]
            for action_index, action in enumerate(actions):
                explicit_anchor = str(action.anchor_task_id or "").strip()
                if explicit_anchor:
                    target = assignments_by_id.get(explicit_anchor)
                    if target is None:
                        raise PathPlanningError(
                            "Explicit charging anchor is missing or belongs "
                            "to another robot:"
                            f"{schedule.robot_id}:{explicit_anchor}"
                        )
                    by_task.setdefault(target.task_id, []).append(action)
                    retained.append(action)
                    bindings.setdefault(schedule.robot_id, []).append(
                        {
                            "action_index": len(retained) - 1,
                            "task_id": target.task_id,
                            "binding_source": "explicit_anchor_task_id",
                        }
                    )
                    continue
                prior_task_id = next(
                    (
                        str(item.get("task_id"))
                        for item in robot_prior
                        if isinstance(item, dict)
                        and int(item.get("action_index", -1)) == action_index
                        and str(item.get("task_id", "")) in assignments_by_id
                    ),
                    None,
                )
                target = assignments_by_id.get(prior_task_id or "")
                if target is None:
                    target = next(
                        (
                            assignment
                            for assignment in assignments
                            if assignment.planned_start_time is not None
                            and int(assignment.planned_start_time)
                            >= int(action.planned_end_time)
                        ),
                        None,
                    )
                if target is None and sequence:
                    fallback_index = min(action_index, len(sequence) - 1)
                    target = assignments_by_id.get(sequence[fallback_index])
                if target is None:
                    orphaned += 1
                    continue
                by_task.setdefault(target.task_id, []).append(action)
                retained.append(action)
                bindings.setdefault(schedule.robot_id, []).append(
                    {
                        "action_index": len(retained) - 1,
                        "task_id": target.task_id,
                        "binding_source": (
                            "preserved_mapping"
                            if prior_task_id == target.task_id
                            else "planned_time_boundary"
                            if target.planned_start_time is not None
                            else "robot_task_sequence"
                        ),
                    }
                )
            schedule.charging_actions = retained
        return by_task, orphaned, bindings

    def _stationary_reservation_horizon(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
    ) -> int:
        """Return a finite horizon covering every per-robot planning chain."""

        maximum_charge_duration = max(
            (
                self._conservative_charge_duration(action)
                for schedule in plan.robot_schedules
                for action in schedule.charging_actions
            ),
            default=0,
        )
        latest_scheduled = max(
            [
                self.start_time_floor,
                *self.initial_robot_available_time.values(),
                *[
                    int(value)
                    for assignment in plan.assignments
                    for value in (
                        assignment.planned_start_time,
                        assignment.planned_end_time,
                    )
                    if value is not None
                ],
            ]
        )
        return max(
            self.start_time_floor + self.max_time,
            latest_scheduled + 2 * self.max_time + maximum_charge_duration,
        )

    def _conservative_charge_duration(
        self,
        action: ChargingAction,
    ) -> int:
        """Bound stationary holds for intervals MAPF may physically expand."""

        declared = max(
            1,
            int(action.planned_end_time) - int(action.planned_start_time),
        )
        if self.chargers is None:
            return declared
        candidates = [
            charger
            for charger in self.chargers
            if ChargerStatus(charger.status) == ChargerStatus.AVAILABLE
            and charger.position == action.charging_position
            and (
                action.charger_id is None
                or charger.charger_id == action.charger_id
            )
        ]
        if len(candidates) != 1:
            return declared
        try:
            physical_upper_bound = required_charging_steps(
                0,
                action.battery_after,
                candidates[0].charging_rate,
            )
        except ValueError:
            return declared
        return max(declared, physical_upper_bound)

    @staticmethod
    def _task_time_boundaries(
        plan: SchedulePlan,
        original_start_times: dict[str, int],
        planning_order: list[ScheduleAssignment] | None = None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Return boundaries from the same per-robot order MAPF will execute."""

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in planning_order or plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(
                assignment
            )
        next_start_by_task: dict[str, int] = {}
        first_start_by_robot: dict[str, int] = {}
        for robot_id, assignments in assignments_by_robot.items():
            ordered = list(assignments)
            if ordered:
                first_start_by_robot[robot_id] = original_start_times.get(
                    ordered[0].task_id,
                    0,
                )
            for current, following in zip(ordered, ordered[1:]):
                next_start_by_task[current.task_id] = original_start_times.get(
                    following.task_id,
                    0,
                )
        return next_start_by_task, first_start_by_robot

    @staticmethod
    def _release_stationary_hold(
        reservation_table: ReservationTable,
        stationary_holds: dict[str, tuple[Position, int, int]],
        robot_id: str,
        *,
        release_from: int | None = None,
    ) -> None:
        hold = stationary_holds.pop(robot_id, None)
        if hold is None:
            return
        position, hold_start, hold_end = hold
        release_start = (
            hold_start
            if release_from is None
            else max(hold_start, int(release_from))
        )
        reservation_table.release_stationary_interval(
            robot_id,
            position,
            release_start,
            hold_end,
        )
        if release_start > hold_start:
            # The prefix remains a real, finite idle reservation.  It no longer
            # needs mutable hold bookkeeping after the robot starts moving.
            return

    @staticmethod
    def _set_stationary_hold(
        reservation_table: ReservationTable,
        stationary_holds: dict[str, tuple[Position, int, int]],
        robot_id: str,
        position: Position,
        start_time: int,
        end_time: int,
    ) -> None:
        existing = stationary_holds.pop(robot_id, None)
        if existing is not None:
            reservation_table.release_stationary_interval(
                robot_id,
                existing[0],
                existing[1],
                existing[2],
            )
        start = max(0, int(start_time))
        end = int(end_time)
        if start > end:
            return
        copied = deepcopy(position)
        reservation_table.reserve_stationary_interval(
            robot_id,
            copied,
            start,
            end,
        )
        stationary_holds[robot_id] = (copied, start, end)

    def _plan_charging_prefix(
        self,
        *,
        robot: Robot,
        action: ChargingAction,
        reservation_table: ReservationTable,
        available_time: int,
        planned_plan: SchedulePlan,
        charger_reservations: dict[tuple[str, int], set[str]],
    ) -> list[PathStep]:
        """Plan an executable approach and half-open charging dwell prefix."""

        if action.charging_position is None:
            raise PathPlanningError(
                f"Charging action for {robot.robot_id} has no position"
            )
        target = action.charging_position
        declared_duration = max(
            1,
            int(action.planned_end_time) - int(action.planned_start_time),
        )
        physical_resolution = self._physical_charger_for_action(action)
        physical_charger = (
            physical_resolution[0]
            if physical_resolution is not None
            else None
        )
        charger_binding_source = (
            physical_resolution[1]
            if physical_resolution is not None
            else "legacy_registry_absent"
        )
        physical_charger_capacity = (
            physical_charger_capacity_for(
                self.warehouse_map.metadata,
                (int(physical_charger.position.x), int(physical_charger.position.y)),
                1,
            )
            if physical_charger is not None
            else None
        )
        old_end_time = int(action.planned_end_time)
        candidate_start = max(
            int(action.planned_start_time),
            int(available_time),
        )
        moved_to_charger = robot.position != target
        approach_buffer = 1 if moved_to_charger else 0

        for _ in range(max(10, self.max_time * 4)):
            # Legacy artifacts keep their declared interval exactly.  Modern
            # ID-bound actions must wait until the authoritative arrival
            # battery is known before their physical duration can be derived.
            if physical_charger is None and not _vertex_window_available(
                reservation_table,
                target,
                candidate_start - approach_buffer,
                candidate_start + declared_duration,
                robot.robot_id,
            ):
                candidate_start += 1
                continue
            goal_time = candidate_start - approach_buffer
            wait_horizon = max(0, goal_time - int(available_time))
            planner = TimeExpandedAStarPlanner(
                self.warehouse_map,
                reservation_table=reservation_table,
                max_time=self.max_time + wait_horizon,
                allow_wait=self.allow_wait,
            )
            approach = planner.plan_positions(
                robot.robot_id,
                robot.position,
                target,
                start_time=max(0, int(available_time)),
                goal_not_before=goal_time,
            )
            arrival_time = approach[-1].t if approach else int(available_time)
            required_start = arrival_time + approach_buffer
            if required_start > candidate_start:
                candidate_start = required_start
                continue

            approach_distance = _movement_distance(approach)
            declared_battery_before = float(action.battery_before)
            arrival_battery = max(
                -1.0,
                float(robot.battery)
                - approach_distance * self.movement_energy_rate_per_edge,
            )
            if arrival_battery < 0.0:
                adjustment = {
                    "robot_id": robot.robot_id,
                    "charger_id": action.charger_id,
                    "charging_position": target.model_dump(mode="json"),
                    "approach_distance": approach_distance,
                    "movement_energy_rate_per_edge": self.movement_energy_rate_per_edge,
                    "declared_battery_before": round(declared_battery_before, 4),
                    "arrival_battery_before": round(arrival_battery, 4),
                    "target_battery_after": round(float(action.battery_after), 4),
                    "energy_reachable": False,
                }
                planned_plan.metrics.setdefault(
                    "charging_approach_energy_adjustments",
                    [],
                ).append(adjustment)
                action.battery_before = round(arrival_battery, 4)
                raise PathPlanningError(
                    f"Robot {robot.robot_id} cannot reach charger at "
                    f"({target.x}, {target.y}); predicted arrival battery "
                    f"{arrival_battery:.4f}."
                )

            duration = declared_duration
            charging_rate: float | None = None
            if physical_charger is not None:
                charging_rate = float(physical_charger.charging_rate)
                try:
                    duration = required_charging_steps(
                        arrival_battery,
                        action.battery_after,
                        charging_rate,
                    )
                except ValueError as exc:
                    raise PathPlanningError(
                        "Invalid physical charging contract for "
                        f"{robot.robot_id}:{physical_charger.charger_id}:{exc}"
                    ) from exc
                if duration <= 0:
                    raise PathPlanningError(
                        "Physical charging action must request a positive "
                        f"battery gain:{robot.robot_id}:"
                        f"{physical_charger.charger_id}"
                    )

            charge_start = candidate_start
            charge_end = charge_start + duration
            if physical_charger is not None and not _charger_window_available(
                charger_reservations,
                physical_charger.charger_id,
                charge_start,
                charge_end,
                robot.robot_id,
                int(physical_charger_capacity or 1),
            ):
                candidate_start += 1
                continue
            if not _vertex_window_available(
                reservation_table,
                target,
                arrival_time,
                charge_end,
                robot.robot_id,
            ):
                candidate_start += 1
                continue

            action.battery_before = round(arrival_battery, 4)
            adjustment = {
                "robot_id": robot.robot_id,
                "charger_id": action.charger_id,
                "charging_position": target.model_dump(mode="json"),
                "approach_distance": approach_distance,
                "movement_energy_rate_per_edge": self.movement_energy_rate_per_edge,
                "declared_battery_before": round(declared_battery_before, 4),
                "arrival_battery_before": round(arrival_battery, 4),
                "target_battery_after": round(float(action.battery_after), 4),
                "energy_reachable": True,
                "declared_charging_steps": declared_duration,
                "required_charging_steps": duration,
                "charging_rate": charging_rate,
                "charging_resource_binding_source": charger_binding_source,
                "physical_charger_capacity": physical_charger_capacity,
                "charging_rate_source": (
                    PHYSICAL_CHARGING_POLICY
                    if physical_charger is not None
                    else "legacy_declared_interval"
                ),
            }
            planned_plan.metrics.setdefault(
                "charging_approach_energy_adjustments",
                [],
            ).append(adjustment)
            action.planned_start_time = charge_start
            action.planned_end_time = charge_end
            _move_planned_charge_battery_point(
                planned_plan,
                robot.robot_id,
                old_end_time,
                charge_end,
                action.battery_after,
            )
            approach_path = RobotPath(
                robot_id=robot.robot_id,
                path=approach,
                distance=float(_movement_distance(approach)),
                estimated_time=(
                    approach[-1].t - approach[0].t if approach else 0
                ),
            )
            reservation_table.reserve_path(approach_path)
            for time_step in range(charge_start, charge_end):
                reservation_table.reserve_vertex(
                    robot.robot_id,
                    target,
                    time_step,
                )
                if physical_charger is not None:
                    charger_reservations.setdefault(
                        (str(physical_charger.charger_id), time_step),
                        set(),
                    ).add(robot.robot_id)
            dwell = [
                PathStep(t=time_step, position=deepcopy(target))
                for time_step in range(arrival_time + 1, charge_end + 1)
            ]
            return _merge_steps(approach, dwell)

        raise PathPlanningError(
            f"No capacity-feasible charging slot for {robot.robot_id} at "
            f"({target.x}, {target.y})"
        )

    def _physical_charger_for_action(
        self,
        action: ChargingAction,
    ) -> tuple[Charger, str] | None:
        """Resolve an explicit physical resource without legacy guessing."""

        if self.chargers is None:
            return None
        if not self.chargers:
            raise PathPlanningError(
                "Authoritative physical charger registry is empty"
            )
        if action.charger_id is None:
            matching = [
                charger
                for charger in self.chargers
                if charger.position == action.charging_position
                and charger.position in self.warehouse_map.charging_zones
            ]
            if len(matching) != 1:
                raise PathPlanningError(
                    "Legacy charging position must resolve to exactly one "
                    "registered physical charger before status validation:"
                    f"matches={len(matching)}"
                )
            if ChargerStatus(matching[0].status) != ChargerStatus.AVAILABLE:
                raise PathPlanningError(
                    "Legacy charging position resolves to an unavailable "
                    f"physical charger:{matching[0].charger_id}"
                )
            return matching[0], "legacy_unique_position"
        matching_ids = [
            candidate
            for candidate in self.chargers
            if candidate.charger_id == action.charger_id
        ]
        if not matching_ids:
            raise PathPlanningError(
                f"Declared physical charger is not registered:{action.charger_id}"
            )
        if len(matching_ids) > 1:
            raise PathPlanningError(
                f"Declared physical charger ID is duplicated:{action.charger_id}"
            )
        charger = matching_ids[0]
        if action.charging_position != charger.position:
            raise PathPlanningError(
                "Declared physical charger position mismatch:"
                f"{action.charger_id}"
            )
        if charger.position not in self.warehouse_map.charging_zones:
            raise PathPlanningError(
                "Declared physical charger is not registered on the "
                f"warehouse map:{action.charger_id}"
            )
        if ChargerStatus(charger.status) != ChargerStatus.AVAILABLE:
            raise PathPlanningError(
                f"Declared physical charger is unavailable:{action.charger_id}"
            )
        return charger, "explicit_charger_id"

    @staticmethod
    def _attach_terminal_egress(
        plan: SchedulePlan,
        egress_by_robot: dict[str, TerminalEgressPlan],
    ) -> None:
        """Attach freshly planned terminal segments to typed robot schedules."""

        schedules = {schedule.robot_id: schedule for schedule in plan.robot_schedules}
        for robot_id, terminal_egress in sorted(egress_by_robot.items()):
            schedule = schedules.get(robot_id)
            if schedule is None:
                schedule = RobotTaskSequence(robot_id=robot_id)
                plan.robot_schedules.append(schedule)
                schedules[robot_id] = schedule
            schedule.terminal_egress = deepcopy(terminal_egress)

    def _synchronize_global_schedule(self, plan: SchedulePlan) -> None:
        """Backfill task timing and per-robot routes after sequential MAPF."""

        assignments_by_task = {assignment.task_id: assignment for assignment in plan.assignments}
        service_end_times = plan.metrics.get("task_service_end_times", {})
        if not isinstance(service_end_times, dict):
            service_end_times = {}
        if plan.plan_scope == "global":
            for record in plan.task_records:
                assignment = assignments_by_task.get(record.task_id)
                if assignment is None:
                    continue
                record.assigned_robot = assignment.robot_id
                record.status = assignment.status
                record.planned_start_time = assignment.planned_start_time
                record.planned_end_time = int(
                    service_end_times.get(
                        record.task_id,
                        assignment.planned_end_time,
                    )
                ) if assignment.planned_end_time is not None else None

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
        for schedule in plan.robot_schedules:
            robot_assignments = sorted(
                assignments_by_robot.get(schedule.robot_id, []),
                key=lambda item: (item.planned_start_time or 0, item.task_id),
            )
            schedule.task_sequence = [item.task_id for item in robot_assignments]
            schedule.planned_start_time = (
                robot_assignments[0].planned_start_time if robot_assignments else None
            )
            schedule.planned_end_time = (
                robot_assignments[-1].planned_end_time if robot_assignments else None
            )
            route = []
            for assignment in robot_assignments:
                if assignment.path is None:
                    continue
                steps = assignment.path.path
                if route and steps and route[-1] == steps[0]:
                    steps = steps[1:]
                route.extend(steps)
            if schedule.terminal_egress is not None:
                route.extend(deepcopy(schedule.terminal_egress.path.path))
                schedule.planned_end_time = (
                    schedule.terminal_egress.planned_end_time
                )
            schedule.route = route
            schedule.status = "path_planned" if route else schedule.status

    def get_planning_order(
        self,
        assignments: list[ScheduleAssignment],
        tasks_by_id: dict[str, Task],
    ) -> list[ScheduleAssignment]:
        """Order assignments by task priority, deadline, and allocation score."""

        return sorted(
            assignments,
            key=lambda assignment: (
                assignment.planned_start_time or 0,
                -tasks_by_id[assignment.task_id].priority if assignment.task_id in tasks_by_id else 0,
                tasks_by_id[assignment.task_id].deadline if assignment.task_id in tasks_by_id else 10**9,
                -assignment.score,
                assignment.task_id,
            ),
        )


def _terminal_parking_targets(
    warehouse_map: WarehouseMap,
    robots: list[Robot],
    tasks: list[Task],
) -> dict[str, tuple[str, Position, str]]:
    """Resolve fixed home bays, with a deterministic legacy-map fallback.

    A robot cannot disappear after delivery, but leaving it indefinitely on a
    shared workstation or delivery point also makes later service physically
    impossible.  Research datasets declare auditable fixed home bays.  Older
    maps remain usable through derived boundary staging cells, with that source
    recorded explicitly in the resulting plan.
    """

    raw_terminal = warehouse_map.metadata.get("terminal_parking", {})
    if not isinstance(raw_terminal, dict):
        raw_terminal = {}
    raw_bays = raw_terminal.get("bays", [])
    if not isinstance(raw_bays, list):
        raw_bays = []
    declared_bays: dict[str, Position] = {}
    for raw_bay in raw_bays:
        if not isinstance(raw_bay, dict):
            continue
        parking_id = str(raw_bay.get("parking_id", "")).strip()
        raw_position = raw_bay.get("position")
        if not parking_id or not isinstance(raw_position, dict):
            continue
        try:
            declared_bays[parking_id] = Position(
                x=int(raw_position["x"]),
                y=int(raw_position["y"]),
            )
        except (KeyError, TypeError, ValueError):
            continue

    selected: set[tuple[int, int]] = set()
    result: dict[str, tuple[str, Position, str]] = {}
    for robot in sorted(robots, key=lambda item: item.robot_id):
        home_id = str(robot.metadata.get("home_parking_id", "")).strip()
        home_position = declared_bays.get(home_id)
        if (
            home_position is not None
            and (home_position.x, home_position.y) not in selected
        ):
            selected.add((home_position.x, home_position.y))
            result[robot.robot_id] = (
                home_id,
                deepcopy(home_position),
                "fixed_home_bay",
            )

    for robot in sorted(robots, key=lambda item: item.robot_id):
        if robot.robot_id in result:
            continue
        available_declared = [
            (parking_id, position)
            for parking_id, position in declared_bays.items()
            if (position.x, position.y) not in selected
        ]
        if not available_declared:
            continue
        parking_id, target = min(
            available_declared,
            key=lambda item: (
                abs(item[1].x - robot.position.x)
                + abs(item[1].y - robot.position.y),
                item[0],
            ),
        )
        selected.add((target.x, target.y))
        result[robot.robot_id] = (
            parking_id,
            deepcopy(target),
            "declared_parking_bay_fallback",
        )

    forbidden = {
        (position.x, position.y)
        for position in (
            list(warehouse_map.obstacles)
            + list(warehouse_map.workstations)
            + list(warehouse_map.delivery_points)
            + list(warehouse_map.charging_zones)
            + list(warehouse_map.congestion_zones)
            + [cell for aisle in warehouse_map.narrow_aisles for cell in aisle]
            + [task.pickup_location for task in tasks]
            + [task.delivery_location for task in tasks]
            + [robot.position for robot in robots]
        )
    }
    candidates = [
        Position(x=x, y=y)
        for y in range(int(warehouse_map.height))
        for x in range(int(warehouse_map.width))
        if (x, y) not in forbidden
    ]
    for robot in sorted(robots, key=lambda item: item.robot_id):
        if robot.robot_id in result:
            continue
        available = [
            position
            for position in candidates
            if (position.x, position.y) not in selected
        ]
        if available:
            target = min(
                available,
                key=lambda position: (
                    0
                    if position.x in {0, int(warehouse_map.width) - 1}
                    or position.y in {0, int(warehouse_map.height) - 1}
                    else 1,
                    abs(position.x - robot.position.x)
                    + abs(position.y - robot.position.y),
                    position.y,
                    position.x,
                ),
            )
        else:
            # Degenerate maps may have no dedicated staging cell.  Retaining
            # the real initial position is safer than releasing occupancy.
            target = deepcopy(robot.position)
        selected.add((target.x, target.y))
        result[robot.robot_id] = (
            f"derived-parking-{robot.robot_id}",
            deepcopy(target),
            "deterministic_non_resource_staging_cell",
        )
    return result


def _merge_steps(
    left: list[PathStep],
    right: list[PathStep],
) -> list[PathStep]:
    """Merge two continuous path segments without duplicate time samples."""

    merged = [deepcopy(step) for step in left]
    for step in right:
        if merged and step.t == merged[-1].t:
            if step.position != merged[-1].position:
                raise PathPlanningError(
                    "Path segments disagree at the same time step: "
                    f"t={step.t}, left={merged[-1].position}, "
                    f"right={step.position}."
                )
            continue
        if merged and step.t < merged[-1].t:
            raise PathPlanningError(
                "Path segments are not time ordered: "
                f"{step.t} follows {merged[-1].t}."
            )
        merged.append(deepcopy(step))
    return merged


def _movement_distance(steps: list[PathStep]) -> int:
    """Count physical grid edges while excluding explicit wait samples."""

    return sum(
        abs(int(current.position.x) - int(previous.position.x))
        + abs(int(current.position.y) - int(previous.position.y))
        for previous, current in zip(steps, steps[1:])
    )


def _congestion_risk(
    steps: list[PathStep],
    warehouse_map: WarehouseMap,
) -> float:
    """Return the observed congestion-zone share for one path segment."""

    if not steps:
        return 0.0
    congested = {
        (int(position.x), int(position.y))
        for position in warehouse_map.congestion_zones
    }
    samples = sum(
        (int(step.position.x), int(step.position.y)) in congested
        for step in steps
    )
    return round(samples / len(steps), 4)


def _vertex_window_available(
    reservation_table: ReservationTable,
    position: Position,
    start_time: int,
    end_time: int,
    robot_id: str,
) -> bool:
    """Return whether ``[start_time, end_time)`` has resource capacity."""

    return all(
        not reservation_table.is_vertex_reserved(
            position,
            time_step,
            ignore_robot_id=robot_id,
        )
        for time_step in range(max(0, int(start_time)), max(0, int(end_time)))
    )


def _charger_window_available(
    reservations: dict[tuple[str, int], set[str]],
    charger_id: str,
    start_time: int,
    end_time: int,
    robot_id: str,
    capacity: int,
) -> bool:
    """Return whether one physical charger identity has a free service slot."""

    resolved_capacity = max(1, int(capacity))
    return all(
        len(
            reservations.get((str(charger_id), time_step), set())
            - {str(robot_id)}
        )
        < resolved_capacity
        for time_step in range(max(0, int(start_time)), max(0, int(end_time)))
    )


def _move_planned_charge_battery_point(
    plan: SchedulePlan,
    robot_id: str,
    old_end_time: int,
    new_end_time: int,
    battery_after: float,
) -> None:
    """Keep the charging action and its battery evidence on the same time."""

    schedule = next(
        (item for item in plan.robot_schedules if item.robot_id == robot_id),
        None,
    )
    if schedule is None:
        return
    matching_points = [
        point
        for point in schedule.battery_curve
        if point.source in {"planned_charge", "agent_validated_charge"}
        and int(point.time_step) == int(old_end_time)
        and abs(float(point.battery) - float(battery_after)) < 1e-6
    ]
    for point in matching_points:
        point.time_step = int(new_end_time)
    if matching_points:
        schedule.battery_curve.sort(
            key=lambda point: (int(point.time_step), str(point.source))
        )
