"""Plan execution engine for time-step simulation."""

from __future__ import annotations

from typing import Any

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import ChargingAction, SchedulePlan
from hmars.simulation.runtime_state import RuntimeStateStore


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
        active_by_robot: dict[str, list[str]] = {}
        for assignment in plan.assignments:
            task = runtime_store.get_task(assignment.task_id)
            if (
                assignment.path is None
                or task is None
                or task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}
                or time_step < _task_release_time(task, assignment.planned_start_time)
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

        energized_robots: set[str] = set(charging_robots)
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
            release_time = _task_release_time(task, assignment.planned_start_time)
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
            movement_edges = abs(int(next_position.x) - int(previous_position.x)) + abs(
                int(next_position.y) - int(previous_position.y)
            )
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
            if step_index >= len(path_steps) // 2:
                task.pickup_done = True
                task.phase = "to_delivery"
                robot.task_phase = "to_delivery"
                robot.next_target = task.delivery_location
            if step_index == len(path_steps) - 1:
                task.delivery_done = True
                task.status = TaskStatus.COMPLETED
                task.phase = "completed"
                task.finish_time = time_step
                deadline = task.metadata.get("deadline") if isinstance(task.metadata, dict) else None
                task.delay = max(0, time_step - int(deadline)) if deadline is not None else 0
                robot.status = RobotStatus.IDLE
                robot.current_task_id = None
                robot.task_phase = "idle"
                robot.next_target = None
                robot.metadata["terminal_resource_release_time"] = (
                    time_step + self.terminal_dwell_steps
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

    def _execute_charging_actions(
        self,
        time_step: int,
        plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        notes: list[str],
    ) -> set[str]:
        """Execute active charging intervals against registered capacity."""

        active: list[tuple[str, str, ChargingAction]] = []
        for schedule in plan.robot_schedules:
            for index, action in enumerate(schedule.charging_actions):
                action_id = _charging_action_id(plan.plan_id, schedule.robot_id, index, action)
                if int(action.planned_start_time) <= time_step < int(action.planned_end_time):
                    active.append((schedule.robot_id, action_id, action))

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
                for outcome in outcomes.values():
                    if (
                        isinstance(outcome, dict)
                        and outcome.get("status") == "pending"
                        and int(outcome.get("planned_end_time", time_step + 1)) <= time_step
                    ):
                        outcome["status"] = "unserved"

        charging_robots: set[str] = set()
        for robot_id, action_id, action in sorted(
            active,
            key=lambda item: (int(item[2].planned_start_time), item[0], item[1]),
        ):
            robot = runtime_store.get_robot(robot_id)
            if robot is None or robot.status == RobotStatus.FAULT:
                continue
            outcomes = robot.metadata.setdefault("charging_action_outcomes", {})
            outcome = outcomes.setdefault(
                action_id,
                {
                    "action_id": action_id,
                    "planned_start_time": int(action.planned_start_time),
                    "planned_end_time": int(action.planned_end_time),
                    "status": "pending",
                    "reason": None,
                },
            )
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
            resources = runtime_store.charging_resources_at(location, time_step)
            occupied_charger_id = None
            for resource in sorted(resources, key=lambda item: str(item.get("charger_id"))):
                charger_id = str(resource.get("charger_id"))
                if runtime_store.occupy_charger(charger_id, robot_id):
                    occupied_charger_id = charger_id
                    break
            if occupied_charger_id is None:
                outcome.update(status="pending", reason="charging_capacity_unavailable")
                continue

            first_step = outcome.get("status") != "executed"
            duration = max(1, int(action.planned_end_time) - int(action.planned_start_time))
            target_gain = max(0.0, float(action.battery_after) - float(action.battery_before))
            received = min(
                target_gain / duration,
                max(0.0, float(action.battery_after) - float(robot.battery)),
            )
            robot.battery = min(100.0, float(robot.battery) + received)
            robot.charging_energy_received = round(robot.charging_energy_received + received, 6)
            robot.status = RobotStatus.CHARGING
            robot.current_task_id = None
            robot.task_phase = "charging"
            robot.next_target = action.charging_position
            robot.metadata.pop("terminal_resource_release_time", None)
            robot.metadata["active_charging_action_id"] = action_id
            robot.metadata["active_charger_id"] = occupied_charger_id
            outcome.update(
                status="executed",
                reason=None,
                charger_id=occupied_charger_id,
                first_execution_time=outcome.get("first_execution_time", time_step),
                last_execution_time=time_step,
                received_energy=round(float(outcome.get("received_energy", 0.0)) + received, 6),
            )
            if first_step:
                robot.charging_episode_count += 1
                runtime_store.charging_episodes.append(
                    {
                        "action_id": action_id,
                        "robot_id": robot_id,
                        "charger_id": occupied_charger_id,
                        "start_time": time_step,
                        "planned_end_time": int(action.planned_end_time),
                    }
                )
                notes.append(
                    f"Robot {robot_id} started charging at {occupied_charger_id} "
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


def _charging_action_id(
    plan_id: str,
    robot_id: str,
    index: int,
    action: ChargingAction,
) -> str:
    return (
        f"{plan_id}:charge:{robot_id}:{index}:"
        f"{int(action.planned_start_time)}-{int(action.planned_end_time)}"
    )
