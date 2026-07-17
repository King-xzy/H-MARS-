"""Runtime state construction and storage for simulation."""

from __future__ import annotations

from copy import deepcopy

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import Conflict, SchedulePlan, WarehouseState
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame


class RuntimeStateBuilder:
    """Build runtime robot and task states."""

    def build_robot_states(self, state: WarehouseState, plan: SchedulePlan) -> list[RuntimeRobotState]:
        """Build robot runtime states, preserving unassigned robots too."""

        task_by_robot = {assignment.robot_id: assignment.task_id for assignment in plan.assignments}
        return [
            RuntimeRobotState(
                robot_id=robot.robot_id,
                position=deepcopy(robot.position),
                battery=robot.battery,
                status=RobotStatus.BUSY if robot.robot_id in task_by_robot else robot.status,
                current_task_id=task_by_robot.get(robot.robot_id),
            )
            for robot in state.robots
        ]

    def build_task_states(self, plan: SchedulePlan, state: WarehouseState | None = None) -> list[RuntimeTaskState]:
        """Build task runtime states from plan assignments."""

        orders = {order.order_id: order for order in state.orders} if state else {}
        return [
            RuntimeTaskState(
                task_id=assignment.task_id,
                order_id=assignment.order_id,
                assigned_robot_id=assignment.robot_id,
                status=TaskStatus.ASSIGNED,
                phase="pending",
                pickup_location=deepcopy(orders[assignment.order_id].pickup_location) if assignment.order_id in orders else None,
                delivery_location=deepcopy(orders[assignment.order_id].delivery_location) if assignment.order_id in orders else None,
                metadata={"deadline": orders[assignment.order_id].deadline} if assignment.order_id in orders else {},
            )
            for assignment in plan.assignments
        ]


class RuntimeStateStore:
    """Mutable runtime state store."""

    def __init__(
        self,
        robot_states: list[RuntimeRobotState],
        task_states: list[RuntimeTaskState],
        active_plan: SchedulePlan | None = None,
    ):
        """Create store."""

        self.robots = {robot.robot_id: robot for robot in robot_states}
        self.tasks = {task.task_id: task for task in task_states}
        self.current_time = 0
        self.active_plan = deepcopy(active_plan)
        self.reservations: dict[str, object] = {}
        self.charger_state: dict[str, object] = {}

    def apply_plan(
        self,
        plan: SchedulePlan,
        time_step: int,
        affected_task_ids: set[str] | None = None,
    ) -> None:
        """Atomically replace pending assignments after validated replanning."""

        scoped_tasks = set(affected_task_ids or [item.task_id for item in plan.assignments])
        scoped_robots = {
            item.robot_id
            for item in plan.assignments
            if item.task_id in scoped_tasks
        }
        for robot in self.robots.values():
            if robot.status != RobotStatus.FAULT and robot.robot_id in scoped_robots:
                robot.current_task_id = None
                robot.current_path_index = 0
                robot.completed_path_steps = 0
                robot.blocked = False
                robot.status = RobotStatus.IDLE
        first_assignment_by_robot = {}
        for assignment in sorted(
            plan.assignments,
            key=lambda item: (item.planned_start_time or time_step, item.task_id),
        ):
            if assignment.task_id not in scoped_tasks:
                continue
            task = self.tasks.get(assignment.task_id)
            robot = self.robots.get(assignment.robot_id)
            if task is None or robot is None or robot.status == RobotStatus.FAULT or task.status == TaskStatus.COMPLETED:
                continue
            task.assigned_robot_id = assignment.robot_id
            task.status = TaskStatus.ASSIGNED
            task.phase = "replanned_pending"
            task.replanned = True
            first_assignment_by_robot.setdefault(assignment.robot_id, assignment)
        for robot_id, assignment in first_assignment_by_robot.items():
            robot = self.robots[robot_id]
            robot.current_task_id = assignment.task_id
            robot.status = RobotStatus.BUSY
        self.current_time = time_step
        self.active_plan = deepcopy(plan)
        for robot_id in scoped_robots:
            self.reservations.pop(robot_id, None)
        self.reservations.update(
            {
                assignment.robot_id: [step.model_dump(mode="json") for step in assignment.path.path]
                for assignment in plan.assignments
                if assignment.path is not None and assignment.task_id in scoped_tasks
            }
        )

    def get_robot(self, robot_id: str) -> RuntimeRobotState | None:
        """Get robot state."""

        return self.robots.get(robot_id)

    def update_robot(self, robot_state: RuntimeRobotState):
        """Update robot state."""

        self.robots[robot_state.robot_id] = robot_state

    def get_task(self, task_id: str) -> RuntimeTaskState | None:
        """Get task state."""

        return self.tasks.get(task_id)

    def update_task(self, task_state: RuntimeTaskState):
        """Update task state."""

        self.tasks[task_state.task_id] = task_state

    def snapshot(
        self,
        time_step: int,
        active_events: list | None = None,
        notes: list[str] | None = None,
        plan_id: str | None = None,
    ) -> SimulationFrame:
        """Return immutable simulation frame."""

        occupancy: dict[tuple[int, int], list[str]] = {}
        for robot in self.robots.values():
            key = (robot.position.x, robot.position.y)
            occupancy.setdefault(key, []).append(robot.robot_id)
        conflicts = [
            Conflict(
                conflict_id=f"runtime_vertex_{time_step}_{x}_{y}",
                conflict_type="runtime_vertex",
                robot_ids=sorted(robot_ids),
                time_step=time_step,
                position={"x": x, "y": y},
                description=f"Runtime robots share position ({x}, {y}) at t={time_step}.",
            )
            for (x, y), robot_ids in occupancy.items()
            if len(robot_ids) > 1
        ]

        return SimulationFrame(
            time_step=time_step,
            plan_id=plan_id,
            robot_states=[deepcopy(robot) for robot in self.robots.values()],
            task_states=[deepcopy(task) for task in self.tasks.values()],
            active_events=active_events or [],
            conflicts=conflicts,
            notes=notes or [],
            metrics={
                "completed_task_count": sum(1 for task in self.tasks.values() if task.delivery_done),
                "failed_task_count": sum(1 for task in self.tasks.values() if task.status == TaskStatus.FAILED),
                "active_robot_count": sum(1 for robot in self.robots.values() if robot.status == RobotStatus.BUSY),
                "active_plan_id": self.active_plan.plan_id if self.active_plan is not None else plan_id,
            },
        )
