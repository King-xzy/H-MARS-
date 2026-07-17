"""Plan execution engine for time-step simulation."""

from __future__ import annotations

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import SchedulePlan
from hmars.simulation.runtime_state import RuntimeStateStore


class ExecutionEngine:
    """Execute RobotPath steps against runtime state."""

    def __init__(self, battery_consumption_per_step: float = 0.2):
        """Create execution engine."""

        self.battery_consumption_per_step = battery_consumption_per_step

    def step(self, time_step: int, plan: SchedulePlan, runtime_store: RuntimeStateStore) -> list[str]:
        """Execute one time step and return notes."""

        notes: list[str] = []
        for assignment in plan.assignments:
            robot = runtime_store.get_robot(assignment.robot_id)
            task = runtime_store.get_task(assignment.task_id)
            if robot is None or task is None:
                notes.append(f"Missing runtime state for assignment {assignment.task_id}/{assignment.robot_id}.")
                continue
            if not assignment.path:
                notes.append(f"Assignment {assignment.task_id} has no path.")
                continue
            if robot.status == RobotStatus.FAULT or robot.blocked:
                notes.append(f"Robot {robot.robot_id} is blocked or faulted and did not move.")
                continue
            path_steps = assignment.path.path
            step_index = next((index for index, path_step in enumerate(path_steps) if path_step.t == time_step), None)
            if step_index is None:
                continue
            robot.position = path_steps[step_index].position
            robot.current_path_index = step_index
            robot.completed_path_steps = max(robot.completed_path_steps, step_index + 1)
            robot.current_task_id = assignment.task_id
            robot.status = RobotStatus.BUSY
            robot.task_phase = "to_pickup" if not task.pickup_done else "to_delivery"
            robot.next_target = task.pickup_location if not task.pickup_done else task.delivery_location
            robot.battery = max(-1.0, robot.battery - self.battery_consumption_per_step)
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
                notes.append(f"Task {task.task_id} completed by robot {robot.robot_id}.")
            runtime_store.update_robot(robot)
            runtime_store.update_task(task)
        return notes
