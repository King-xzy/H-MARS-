"""Plan execution engine for time-step simulation."""

from __future__ import annotations

from typing import Any

from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    charging_step_gain,
    required_charging_steps,
)
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import ChargingAction, SchedulePlan
from hmars.simulation.charging_identity import charging_action_id
from hmars.simulation.runtime_state import RuntimeStateStore


# Backwards-compatible private import retained for callers that used the old
# execution-engine helper.  New code must import ``charging_action_id`` from
# ``hmars.simulation.charging_identity`` directly.
_charging_action_id = charging_action_id


class ExecutionEngine:
    """Execute paths and planned charging actions against runtime state."""

    def __init__(
        self,
        battery_consumption_per_step: float = 0.2,
        idle_battery_consumption_per_step: float = 0.0,
        terminal_dwell_steps: int = 2,
    ):
        """Create execution engine with separately auditable energy rates."""

        self.battery_consumption_per_step = max(0.0, float(battery_consumption_per_step))
        self.idle_battery_consumption_per_step = max(
            0.0,
            float(idle_battery_consumption_per_step),
        )
        self.terminal_dwell_steps = max(0, int(terminal_dwell_steps))

    def step(self, time_step: int, plan: SchedulePlan, runtime_store: RuntimeStateStore) -> list[str]:
        """Execute one time step and return evidence notes."""

        runtime_store.current_time = int(time_step)
        notes: list[str] = []
        charging_robots = self._execute_charging_actions(
            time_step,
            plan,
            runtime_store,
            notes,
        )
        pre_service_robots = self._execute_pre_service_paths(
            time_step,
            plan,
            runtime_store,
            charging_robots,
            notes,
        )
        terminal_egress_robots = self._execute_terminal_egress_paths(
            time_step,
            plan,
            runtime_store,
            charging_robots,
            notes,
        )
        active_by_robot: dict[str, list[str]] = {}
        for assignment in plan.assignments:
            task = runtime_store.get_task(assignment.task_id)
            if (
                assignment.path is None
                or task is None
                or task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}
                or time_step < _task_service_time(plan, assignment, task)
            ):
                continue
            if any(path_step.t == time_step for path_step in assignment.path.path):
                active_by_robot.setdefault(assignment.robot_id, []).append(assignment.task_id)
        ambiguous_robots = {
            robot_id: sorted(task_ids)
            for robot_id, task_ids in active_by_robot.items()
            if len(task_ids) > 1
        }
        for robot_id, task_ids in ambiguous_robots.items():
            robot = runtime_store.get_robot(robot_id)
            if robot is not None:
                conflicts = robot.metadata.setdefault("execution_assignment_conflicts", [])
                conflicts.append({"time_step": time_step, "task_ids": task_ids})
                runtime_store.update_robot(robot)
            notes.append(
                f"Rejected ambiguous execution for robot {robot_id} at t={time_step}: "
                f"simultaneous assignments {task_ids}."
            )

        energized_robots: set[str] = (
            set(charging_robots) | pre_service_robots | terminal_egress_robots
        )
        for assignment in plan.assignments:
            if assignment.robot_id in ambiguous_robots:
                continue
            robot = runtime_store.get_robot(assignment.robot_id)
            task = runtime_store.get_task(assignment.task_id)
            if robot is None or task is None:
                notes.append(f"Missing runtime state for assignment {assignment.task_id}/{assignment.robot_id}.")
                continue
            if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                continue
            release_time = _task_service_time(plan, assignment, task)
            if time_step < release_time:
                continue
            if assignment.robot_id in charging_robots:
                if assignment.path and any(step.t == time_step for step in assignment.path.path):
                    notes.append(
                        f"Robot {robot.robot_id} followed planned charging instead of overlapping "
                        f"task {task.task_id} at t={time_step}."
                    )
                continue
            if not assignment.path:
                notes.append(f"Assignment {assignment.task_id} has no path.")
                continue
            if robot.status == RobotStatus.FAULT or robot.blocked:
                notes.append(f"Robot {robot.robot_id} is blocked or faulted and did not move.")
                continue
            path_steps = assignment.path.path
            step_index = next(
                (index for index, path_step in enumerate(path_steps) if path_step.t == time_step),
                None,
            )
            if step_index is None:
                continue

            previous_position = robot.position
            next_position = path_steps[step_index].position
            if runtime_store.is_cell_blocked(next_position):
                self._record_dynamic_block_wait(
                    robot,
                    time_step,
                    next_position,
                    assignment.task_id,
                    notes,
                )
                runtime_store.update_robot(robot)
                continue
            movement_edges = abs(int(next_position.x) - int(previous_position.x)) + abs(
                int(next_position.y) - int(previous_position.y)
            )
            if movement_edges > 1:
                robot.completed_wait_steps += 1
                robot.metadata.setdefault("task_path_discontinuities", []).append(
                    {
                        "time_step": time_step,
                        "task_id": assignment.task_id,
                        "from": robot.position.model_dump(mode="json"),
                        "to": next_position.model_dump(mode="json"),
                    }
                )
                notes.append(
                    f"Rejected discontinuous task movement for robot "
                    f"{robot.robot_id} at t={time_step}."
                )
                runtime_store.update_robot(robot)
                continue
            robot.position = next_position
            robot.current_path_index = step_index
            if movement_edges > 0:
                consumed = movement_edges * self.battery_consumption_per_step
                robot.completed_path_steps += movement_edges
                robot.movement_energy_consumed = round(
                    robot.movement_energy_consumed + consumed,
                    6,
                )
                robot.battery = max(-1.0, robot.battery - consumed)
                energized_robots.add(robot.robot_id)
            else:
                # The first path node and explicit waits do not represent travel.
                robot.completed_wait_steps += 1
            robot.current_task_id = assignment.task_id
            robot.status = RobotStatus.BUSY
            robot.metadata.pop("terminal_resource_release_time", None)
            robot.task_phase = "to_pickup" if not task.pickup_done else "to_delivery"
            robot.next_target = task.pickup_location if not task.pickup_done else task.delivery_location
            if task.start_time is None:
                task.start_time = time_step
                task.status = TaskStatus.RUNNING
                task.phase = "to_pickup"
            if robot.battery < 0:
                robot.status = RobotStatus.FAULT
                robot.blocked = True
                robot.fault_reason = "battery_depleted"
                task.status = TaskStatus.FAILED
                task.phase = "failed"
                robot.task_phase = "fault"
                notes.append(f"Robot {robot.robot_id} battery depleted; task {task.task_id} failed.")
                runtime_store.update_robot(robot)
                runtime_store.update_task(task)
                continue
            if (
                not task.pickup_done
                and task.pickup_location is not None
                and robot.position == task.pickup_location
            ):
                task.pickup_done = True
                task.phase = "to_delivery"
                robot.task_phase = "to_delivery"
                robot.next_target = task.delivery_location
            service_end_time = _task_service_end_time(plan, assignment)
            if (
                time_step == service_end_time
                and (
                    task.delivery_location is None
                    or robot.position == task.delivery_location
                )
            ):
                task.delivery_done = True
                task.status = TaskStatus.COMPLETED
                task.phase = "completed"
                task.finish_time = time_step
                deadline = task.metadata.get("deadline") if isinstance(task.metadata, dict) else None
                task.delay = max(0, time_step - int(deadline)) if deadline is not None else 0
                terminal_egress = _terminal_egress_for_task(
                    plan,
                    assignment.robot_id,
                    assignment.task_id,
                )
                has_post_service_egress = terminal_egress is not None
                robot.status = (
                    RobotStatus.BUSY
                    if has_post_service_egress
                    else RobotStatus.IDLE
                )
                robot.current_task_id = None
                robot.task_phase = (
                    "terminal_egress_pending"
                    if has_post_service_egress
                    else "legacy_hold_in_place"
                )
                robot.next_target = (
                    terminal_egress.destination_position
                    if has_post_service_egress
                    else None
                )
                if has_post_service_egress:
                    robot.metadata["active_terminal_egress_id"] = (
                        terminal_egress.egress_id
                    )
                    robot.metadata["terminal_egress_status"] = "pending"
                    robot.metadata["parking_bay_id"] = (
                        terminal_egress.destination_id
                    )
                else:
                    robot.metadata["lifecycle_state"] = (
                        "legacy_hold_in_place"
                    )
                notes.append(f"Task {task.task_id} completed by robot {robot.robot_id}.")
            runtime_store.update_robot(robot)
            runtime_store.update_task(task)

        self._apply_idle_energy(
            time_step,
            runtime_store,
            energized_robots,
            notes,
        )
        return notes

    def _execute_terminal_egress_paths(
        self,
        time_step: int,
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        charging_robots: set[str],
        notes: list[str],
    ) -> set[str]:
        """Execute a typed terminal egress independently from task service.

        Task completion remains bound to the delivery sample, while the robot
        body continues along the reserved suffix to its home/staging cell.
        """

        energized: set[str] = set()
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is None or schedule.robot_id in charging_robots:
                continue
            task = runtime_store.get_task(egress.after_task_id)
            robot = runtime_store.get_robot(egress.robot_id)
            if (
                task is None
                or robot is None
                or task.status != TaskStatus.COMPLETED
                or robot.status == RobotStatus.FAULT
                or robot.blocked
            ):
                continue
            if not (
                int(egress.planned_start_time)
                <= int(time_step)
                <= int(egress.planned_end_time)
            ):
                continue
            step_index = next(
                (
                    index
                    for index, path_step in enumerate(egress.path.path)
                    if int(path_step.t) == int(time_step)
                ),
                None,
            )
            if step_index is None:
                continue
            next_position = egress.path.path[step_index].position
            if runtime_store.is_cell_blocked(next_position):
                self._record_dynamic_block_wait(
                    robot,
                    time_step,
                    next_position,
                    None,
                    notes,
                )
                runtime_store.update_robot(robot)
                continue
            movement_edges = abs(int(next_position.x) - int(robot.position.x)) + abs(
                int(next_position.y) - int(robot.position.y)
            )
            if movement_edges > 1 and robot.metadata.get(
                "dynamic_blocked_wait_active"
            ):
                robot.completed_wait_steps += 1
                notes.append(
                    f"Robot {robot.robot_id} safely waited because its terminal "
                    f"egress suffix was invalidated by a dynamic blocked cell at "
                    f"t={time_step}."
                )
                runtime_store.update_robot(robot)
                continue
            if movement_edges > 1:
                robot.status = RobotStatus.FAULT
                robot.blocked = True
                robot.fault_reason = "terminal_egress_path_discontinuity"
                robot.metadata["terminal_egress_status"] = "failed"
                robot.metadata["terminal_egress_failure_reason"] = (
                    "path_discontinuity"
                )
                notes.append(
                    f"Robot {robot.robot_id} terminal egress was discontinuous at t={time_step}."
                )
                runtime_store.update_robot(robot)
                continue
            robot.position = next_position
            robot.current_path_index = step_index
            robot.current_task_id = None
            robot.completed_path_steps += movement_edges
            robot.metadata["active_terminal_egress_id"] = egress.egress_id
            robot.metadata["terminal_egress_status"] = "running"
            robot.metadata["terminal_egress_movement_edges"] = int(
                robot.metadata.get("terminal_egress_movement_edges", 0)
            ) + movement_edges
            if movement_edges:
                consumed = movement_edges * self.battery_consumption_per_step
                robot.movement_energy_consumed = round(
                    robot.movement_energy_consumed + consumed,
                    6,
                )
                robot.battery = max(-1.0, float(robot.battery) - consumed)
                energized.add(robot.robot_id)
            else:
                robot.completed_wait_steps += 1
            if robot.battery < 0:
                robot.status = RobotStatus.FAULT
                robot.blocked = True
                robot.fault_reason = "battery_depleted_during_terminal_egress"
                robot.task_phase = "fault"
                robot.metadata["terminal_egress_status"] = "failed"
                robot.metadata["terminal_egress_failure_reason"] = (
                    "battery_depleted"
                )
                notes.append(
                    f"Robot {robot.robot_id} depleted its battery during terminal egress."
                )
            elif (
                step_index == len(egress.path.path) - 1
                and robot.position == egress.destination_position
            ):
                robot.status = RobotStatus.IDLE
                robot.task_phase = "parked"
                robot.next_target = None
                robot.metadata["terminal_egress_status"] = "completed"
                robot.metadata["completed_terminal_egress_id"] = (
                    egress.egress_id
                )
                robot.metadata["parking_bay_id"] = egress.destination_id
                robot.metadata["lifecycle_state"] = "parked"
                robot.metadata["occupancy_released"] = False
                robot.metadata.pop("active_terminal_egress_id", None)
                notes.append(
                    f"Robot {robot.robot_id} parked after terminal egress at t={time_step}."
                )
            else:
                robot.status = RobotStatus.BUSY
                robot.task_phase = "terminal_egress"
                robot.next_target = egress.destination_position
            runtime_store.update_robot(robot)
        return energized

    def _execute_pre_service_paths(
        self,
        time_step: int,
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        charging_robots: set[str],
        notes: list[str],
    ) -> set[str]:
        """Execute a charging approach without releasing its future task.

        MAPF embeds the approach and charging dwell in the following
        assignment path so traffic validation sees one continuous trajectory.
        The transport task itself must nevertheless remain pending until its
        release boundary.  This method executes only samples before that
        boundary and never updates pickup, delivery, or task start state.
        """

        charging_bound_tasks = _charging_bound_task_ids(plan)
        candidates: dict[str, list[tuple[object, object, object]]] = {}
        for assignment in plan.assignments:
            task = runtime_store.get_task(assignment.task_id)
            if (
                assignment.path is None
                or task is None
                or assignment.task_id not in charging_bound_tasks
            ):
                continue
            release_time = _task_service_time(plan, assignment, task)
            if time_step >= release_time:
                continue
            step = next(
                (
                    path_step
                    for path_step in assignment.path.path
                    if path_step.t == time_step
                ),
                None,
            )
            if step is not None:
                candidates.setdefault(assignment.robot_id, []).append(
                    (assignment, task, step)
                )

        energized: set[str] = set()
        for robot_id, entries in sorted(candidates.items()):
            if robot_id in charging_robots:
                continue
            if len(entries) != 1:
                notes.append(
                    f"Rejected ambiguous pre-service movement for robot "
                    f"{robot_id} at t={time_step}."
                )
                continue
            assignment, task, path_step = entries[0]
            robot = runtime_store.get_robot(robot_id)
            if robot is None or robot.status == RobotStatus.FAULT or robot.blocked:
                continue
            movement_edges = abs(
                int(path_step.position.x) - int(robot.position.x)
            ) + abs(int(path_step.position.y) - int(robot.position.y))
            if runtime_store.is_cell_blocked(path_step.position):
                self._record_dynamic_block_wait(
                    robot,
                    time_step,
                    path_step.position,
                    assignment.task_id,
                    notes,
                )
                runtime_store.update_robot(robot)
                continue
            if movement_edges > 1:
                robot.metadata.setdefault(
                    "pre_service_path_discontinuities",
                    [],
                ).append(
                    {
                        "time_step": time_step,
                        "task_id": assignment.task_id,
                        "from": robot.position.model_dump(mode="json"),
                        "to": path_step.position.model_dump(mode="json"),
                    }
                )
                runtime_store.update_robot(robot)
                notes.append(
                    f"Rejected discontinuous pre-service movement for robot "
                    f"{robot_id} at t={time_step}."
                )
                continue
            robot.position = path_step.position
            if movement_edges:
                consumed = movement_edges * self.battery_consumption_per_step
                robot.completed_path_steps += movement_edges
                robot.movement_energy_consumed = round(
                    robot.movement_energy_consumed + consumed,
                    6,
                )
                robot.battery = max(-1.0, float(robot.battery) - consumed)
                energized.add(robot_id)
            else:
                robot.completed_wait_steps += 1
            robot.current_task_id = None
            robot.status = RobotStatus.BUSY
            robot.task_phase = "pre_service_charging_approach"
            robot.next_target = _next_charging_target(plan, robot_id, time_step)
            robot.metadata.pop("terminal_resource_release_time", None)
            if robot.battery < 0:
                robot.status = RobotStatus.FAULT
                robot.blocked = True
                robot.fault_reason = "battery_depleted_before_task_release"
                task.status = TaskStatus.FAILED
                task.phase = "failed"
                notes.append(
                    f"Robot {robot_id} battery depleted during pre-service "
                    f"charging approach; task {assignment.task_id} failed."
                )
                runtime_store.update_task(task)
            runtime_store.update_robot(robot)
        return energized

    @staticmethod
    def _record_dynamic_block_wait(
        robot,
        time_step: int,
        position,
        task_id: str | None,
        notes: list[str],
    ) -> None:
        """Record a physical wait when the retained path enters a closed cell."""

        robot.completed_wait_steps += 1
        robot.metadata["dynamic_blocked_wait_active"] = True
        robot.metadata.setdefault("dynamic_blocked_waits", []).append(
            {
                "time_step": int(time_step),
                "task_id": task_id,
                "blocked_position": position.model_dump(mode="json"),
            }
        )
        notes.append(
            f"Robot {robot.robot_id} safely waited before dynamic blocked cell "
            f"({position.x}, {position.y}) at t={time_step}."
        )

    def _execute_charging_actions(
        self,
        time_step: int,
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        notes: list[str],
    ) -> set[str]:
        """Execute active charging intervals against registered capacity."""

        active: list[tuple[str, str, ChargingAction]] = []
        declared_actions: dict[str, ChargingAction] = {}
        for schedule in plan.robot_schedules:
            for index, action in enumerate(schedule.charging_actions):
                action_id = charging_action_id(
                    schedule.robot_id,
                    action,
                )
                declared_actions[action_id] = action
                if int(action.planned_start_time) <= time_step < int(action.planned_end_time):
                    active.append((schedule.robot_id, action_id, action))

        active_by_robot: dict[str, list[tuple[str, ChargingAction]]] = {}
        for robot_id, action_id, action in active:
            active_by_robot.setdefault(robot_id, []).append(
                (action_id, action)
            )
        overlapping_robot_ids = {
            robot_id
            for robot_id, actions in active_by_robot.items()
            if len(actions) > 1
        }
        for robot_id in sorted(overlapping_robot_ids):
            robot = runtime_store.get_robot(robot_id)
            if robot is None:
                continue
            outcomes = robot.metadata.setdefault(
                "charging_action_outcomes",
                {},
            )
            for action_id, action in active_by_robot[robot_id]:
                outcome = outcomes.setdefault(
                    action_id,
                    _charging_outcome(action_id, action),
                )
                outcome.update(
                    status="unserved",
                    reason="charging_action_overlap",
                    overlap_time_step=int(time_step),
                )
            runtime_store.release_charger(robot_id)
            robot.metadata.pop("active_charging_action_id", None)
            robot.metadata.pop("active_charger_id", None)
            if robot.status == RobotStatus.CHARGING:
                robot.status = RobotStatus.IDLE
                robot.task_phase = "idle"
            runtime_store.update_robot(robot)

        active = [
            item
            for item in active
            if item[0] not in overlapping_robot_ids
        ]
        active_ids = {action_id for _, action_id, _ in active}
        for robot in runtime_store.robots.values():
            current_action = robot.metadata.get("active_charging_action_id")
            if current_action and current_action not in active_ids:
                runtime_store.release_charger(robot.robot_id)
                robot.metadata.pop("active_charging_action_id", None)
                robot.metadata.pop("active_charger_id", None)
                if robot.status == RobotStatus.CHARGING:
                    robot.status = RobotStatus.IDLE
                    robot.task_phase = "idle"
                runtime_store.update_robot(robot)
            outcomes = (
                robot.metadata.get("charging_action_outcomes", {})
                if isinstance(robot.metadata, dict)
                else {}
            )
            if isinstance(outcomes, dict):
                for action_id, outcome in outcomes.items():
                    if not isinstance(outcome, dict):
                        continue
                    if (
                        int(outcome.get("planned_end_time", time_step + 1))
                        <= time_step
                        and "completion_delta" not in outcome
                    ):
                        action = declared_actions.get(str(action_id))
                        declared_after = (
                            float(action.battery_after)
                            if action is not None
                            else float(
                                outcome.get(
                                    "declared_battery_after",
                                    robot.battery,
                                )
                            )
                        )
                        shortfall = round(
                            max(
                                0.0,
                                declared_after - float(robot.battery),
                            ),
                            6,
                        )
                        outcome["observed_battery_after"] = round(
                            float(robot.battery),
                            6,
                        )
                        outcome["declared_battery_after"] = round(
                            declared_after,
                            6,
                        )
                        outcome["completion_delta"] = shortfall
                        if outcome.get("status") == "pending":
                            outcome.update(
                                status="unserved",
                                reason=(
                                    outcome.get("reason")
                                    or "charging_window_expired_unserved"
                                ),
                            )
                        elif outcome.get("status") in {
                            "executing",
                            "target_reached_holding",
                        } and shortfall > 1e-6:
                            outcome["status"] = (
                                "executed_with_energy_shortfall"
                            )
                            outcome["reason"] = (
                                "observed_battery_below_declared_target"
                            )
                        elif outcome.get("status") in {
                            "executing",
                            "target_reached_holding",
                        }:
                            outcome.update(status="executed", reason=None)

        charging_robots: set[str] = set()
        for robot_id, action_id, action in sorted(
            active,
            key=lambda item: (int(item[2].planned_start_time), item[0], item[1]),
        ):
            robot = runtime_store.get_robot(robot_id)
            if robot is None:
                continue
            outcomes = robot.metadata.setdefault("charging_action_outcomes", {})
            outcome = outcomes.setdefault(
                action_id,
                _charging_outcome(action_id, action),
            )
            if outcome.get("status") == "unserved":
                continue
            if robot.status == RobotStatus.FAULT:
                outcome.update(
                    status="unserved",
                    reason="robot_faulted_before_charge",
                )
                continue
            if action.charging_position is None:
                outcome.update(status="unserved", reason="charging_position_missing")
                continue
            location = (int(action.charging_position.x), int(action.charging_position.y))
            if (int(robot.position.x), int(robot.position.y)) != location:
                outcome.update(
                    status="pending",
                    reason="robot_not_at_charging_position",
                    observed_position=robot.position.model_dump(mode="json"),
                )
                continue
            declared_charger_id = action.charger_id
            if declared_charger_id is not None:
                resource = runtime_store.charger_state.get(
                    str(declared_charger_id)
                )
                resolution_mode = "explicit_id"
                if resource is None:
                    registry_errors = runtime_store.charger_registry_errors.get(
                        str(declared_charger_id),
                        [],
                    )
                    outcome.update(
                        status="unserved",
                        reason="declared_charger_unavailable",
                        failure_code=(
                            registry_errors[0]
                            if registry_errors
                            else "charging_resource_id_missing"
                        ),
                        declared_charger_id=declared_charger_id,
                    )
                    continue
                if tuple(resource.get("position", ())) != location:
                    outcome.update(
                        status="unserved",
                        reason="declared_charger_unavailable",
                        failure_code=(
                            "charging_resource_identity_mismatch"
                        ),
                        declared_charger_id=declared_charger_id,
                    )
                    continue
            else:
                registered = (
                    runtime_store.registered_charging_resources_at(
                        location
                    )
                )
                resolution_mode = "legacy_unique_position"
                if not registered:
                    outcome.update(
                        status="unserved",
                        reason="charging_resource_missing",
                    )
                    continue
                if len(registered) > 1:
                    outcome.update(
                        status="unserved",
                        reason="charging_resource_identity_ambiguous",
                        matching_charger_ids=sorted(
                            str(item.get("charger_id"))
                            for item in registered
                        ),
                    )
                    continue
                resource = registered[0]

            if not bool(resource.get("registered_on_warehouse_map")):
                outcome.update(
                    status="unserved",
                    reason="charging_resource_not_registered_on_map",
                    failure_code="charging_resource_not_registered_on_map",
                    declared_charger_id=declared_charger_id,
                )
                continue

            charger_id = str(resource.get("charger_id"))
            available_ids = {
                str(item.get("charger_id"))
                for item in runtime_store.charging_resources_at(
                    location,
                    time_step,
                )
            }
            if charger_id not in available_ids:
                outcome.update(
                    status="pending",
                    reason=(
                        "declared_charger_unavailable"
                        if declared_charger_id is not None
                        else "charging_resource_status_unavailable"
                    ),
                    failure_code=(
                        "charging_resource_status_unavailable"
                    ),
                    declared_charger_id=declared_charger_id,
                    capacity_blocked_steps=int(
                        outcome.get("capacity_blocked_steps", 0)
                    )
                    + 1,
                )
                continue
            if not runtime_store.occupy_charger(charger_id, robot_id):
                outcome.update(
                    status="pending",
                    reason="charging_capacity_unavailable",
                    declared_charger_id=declared_charger_id,
                    capacity_blocked_steps=int(
                        outcome.get("capacity_blocked_steps", 0)
                    )
                    + 1,
                )
                continue

            charging_rate = float(resource.get("charging_rate", 0.0))
            duration = (
                int(action.planned_end_time)
                - int(action.planned_start_time)
            )
            try:
                required_steps = required_charging_steps(
                    action.battery_before,
                    action.battery_after,
                    charging_rate,
                )
                if required_steps == 0:
                    raise ValueError("charging_zero_gain")
                received = charging_step_gain(
                    robot.battery,
                    action.battery_after,
                    charging_rate,
                )
            except ValueError as exc:
                runtime_store.release_charger(robot_id)
                outcome.update(
                    status="unserved",
                    reason=str(exc),
                    charging_rate=charging_rate,
                )
                continue

            first_step = "first_execution_time" not in outcome
            robot.battery = min(100.0, float(robot.battery) + received)
            robot.charging_energy_received = round(robot.charging_energy_received + received, 6)
            robot.status = RobotStatus.CHARGING
            robot.current_task_id = None
            robot.task_phase = "charging"
            robot.next_target = action.charging_position
            robot.metadata.pop("terminal_resource_release_time", None)
            robot.metadata["active_charging_action_id"] = action_id
            robot.metadata["active_charger_id"] = charger_id
            reached_target = (
                float(robot.battery)
                >= float(action.battery_after) - 1e-6
            )
            outcome.update(
                status=(
                    "target_reached_holding"
                    if reached_target
                    else "executing"
                ),
                reason=None,
                charger_id=charger_id,
                charger_resolution_mode=resolution_mode,
                physics_policy=PHYSICAL_CHARGING_POLICY,
                charging_rate=charging_rate,
                declared_battery_before=float(action.battery_before),
                declared_battery_after=float(action.battery_after),
                planned_steps=duration,
                required_steps=required_steps,
                slack_steps=duration - required_steps,
                first_execution_time=outcome.get("first_execution_time", time_step),
                last_execution_time=time_step,
                executing_steps=int(outcome.get("executing_steps", 0)) + 1,
                received_energy=round(float(outcome.get("received_energy", 0.0)) + received, 6),
            )
            if first_step:
                outcome["observed_battery_before"] = round(
                    float(robot.battery) - received,
                    6,
                )
                try:
                    outcome["runtime_required_steps"] = (
                        required_charging_steps(
                            outcome["observed_battery_before"],
                            action.battery_after,
                            charging_rate,
                        )
                    )
                except ValueError:
                    outcome["runtime_required_steps"] = None
            if reached_target and outcome.get("target_reached_time") is None:
                outcome["target_reached_time"] = int(time_step) + 1
            if first_step:
                robot.charging_episode_count += 1
                runtime_store.charging_episodes.append(
                    {
                        "action_id": action_id,
                        "robot_id": robot_id,
                        "charger_id": charger_id,
                        "start_time": time_step,
                        "planned_end_time": int(action.planned_end_time),
                    }
                )
                notes.append(
                    f"Robot {robot_id} started charging at {charger_id} "
                    f"for action {action_id}."
                )
            charging_robots.add(robot_id)
            runtime_store.update_robot(robot)
        return charging_robots

    def _apply_idle_energy(
        self,
        time_step: int,
        runtime_store: RuntimeStateStore,
        energized_robots: set[str],
        notes: list[str],
    ) -> None:
        """Apply optional idle energy separately from movement consumption."""

        if self.idle_battery_consumption_per_step <= 0:
            return
        for robot in runtime_store.robots.values():
            if (
                robot.robot_id in energized_robots
                or robot.status in {RobotStatus.FAULT, RobotStatus.OFFLINE, RobotStatus.CHARGING}
            ):
                continue
            robot.battery = max(-1.0, float(robot.battery) - self.idle_battery_consumption_per_step)
            robot.idle_energy_consumed = round(
                robot.idle_energy_consumed + self.idle_battery_consumption_per_step,
                6,
            )
            if robot.battery < 0:
                robot.status = RobotStatus.FAULT
                robot.blocked = True
                robot.fault_reason = "battery_depleted_during_idle"
                notes.append(
                    f"Robot {robot.robot_id} battery depleted during idle at t={time_step}."
                )
            runtime_store.update_robot(robot)


def _task_release_time(task: Any, planned_start_time: int | None) -> int:
    values = [int(task.release_time or 0)]
    if isinstance(task.metadata, dict):
        for key in ("release_time", "created_time"):
            try:
                if task.metadata.get(key) is not None:
                    values.append(int(task.metadata[key]))
            except (TypeError, ValueError):
                pass
    if planned_start_time is not None:
        values.append(int(planned_start_time))
    return max(values)


def _task_service_time(
    plan: SchedulePlan,
    assignment: Any,
    task: Any,
) -> int:
    """Return the transport-service boundary after any charging prefix."""

    values = [_task_release_time(task, assignment.planned_start_time)]
    mapping = (
        plan.metrics.get("task_service_start_times", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if isinstance(mapping, dict):
        try:
            if mapping.get(assignment.task_id) is not None:
                values.append(int(mapping[assignment.task_id]))
        except (TypeError, ValueError):
            pass
    return max(values)


def _task_service_end_time(plan: SchedulePlan, assignment: Any) -> int:
    """Return the delivery-completion tick before any physical egress suffix."""

    mapping = (
        plan.metrics.get("task_service_end_times", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if isinstance(mapping, dict):
        try:
            value = mapping.get(assignment.task_id)
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    if assignment.planned_end_time is not None:
        return int(assignment.planned_end_time)
    if assignment.path is not None and assignment.path.path:
        return int(assignment.path.path[-1].t)
    return int(assignment.planned_start_time or 0)


def _terminal_egress_for_task(
    plan: SchedulePlan,
    robot_id: str,
    task_id: str,
) -> Any | None:
    """Return the typed lifecycle segment following one final task."""

    for schedule in plan.robot_schedules:
        egress = schedule.terminal_egress
        if (
            schedule.robot_id == robot_id
            and egress is not None
            and egress.robot_id == robot_id
            and egress.after_task_id == task_id
        ):
            return egress
    return None


def _next_charging_target(
    plan: SchedulePlan,
    robot_id: str,
    time_step: int,
) -> Any:
    """Return the next declared charger position for UI/runtime evidence."""

    schedule = next(
        (item for item in plan.robot_schedules if item.robot_id == robot_id),
        None,
    )
    if schedule is None:
        return None
    action = next(
        (
            item
            for item in sorted(
                schedule.charging_actions,
                key=lambda value: (
                    int(value.planned_start_time),
                    int(value.planned_end_time),
                ),
            )
            if int(item.planned_end_time) >= int(time_step)
            and item.charging_position is not None
        ),
        None,
    )
    return action.charging_position if action is not None else None


def _charging_bound_task_ids(plan: SchedulePlan) -> set[str]:
    """Return tasks explicitly bound to a planned charging prefix."""

    payload = (
        plan.metrics.get("charging_action_task_bindings", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if not isinstance(payload, dict):
        return set()
    return {
        str(row.get("task_id"))
        for rows in payload.values()
        if isinstance(rows, list)
        for row in rows
        if isinstance(row, dict) and row.get("task_id") is not None
    }


def _charging_outcome(
    action_id: str,
    action: ChargingAction,
) -> dict[str, Any]:
    """Create one auditable non-terminal charging outcome."""

    return {
        "action_id": action_id,
        "planned_start_time": int(action.planned_start_time),
        "planned_end_time": int(action.planned_end_time),
        "declared_battery_before": float(action.battery_before),
        "declared_battery_after": float(action.battery_after),
        "declared_charger_id": action.charger_id,
        "status": "pending",
        "reason": None,
        "physics_policy": PHYSICAL_CHARGING_POLICY,
        "received_energy": 0.0,
        "capacity_blocked_steps": 0,
    }
