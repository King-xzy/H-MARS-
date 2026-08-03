"""Runtime state construction and storage for simulation."""

from __future__ import annotations

from copy import deepcopy

from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import Conflict, SchedulePlan, WarehouseState
from hmars.core.resource_capacity import capacity_for
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame


class RuntimeStateBuilder:
    """Build runtime robot and task states."""

    def build_robot_states(self, state: WarehouseState, plan: SchedulePlan) -> list[RuntimeRobotState]:
        """Build robot states without marking future assignments active at t=0."""

        return [
            RuntimeRobotState(
                robot_id=robot.robot_id,
                position=deepcopy(robot.position),
                battery=robot.battery,
                status=(
                    RobotStatus.IDLE
                    if RobotStatus(robot.status) == RobotStatus.BUSY
                    else robot.status
                ),
                current_task_id=None,
                metadata={
                    **deepcopy(robot.metadata),
                    "initial_position": robot.position.model_dump(mode="json"),
                },
            )
            for robot in state.robots
        ]

    def build_task_states(self, plan: SchedulePlan, state: WarehouseState | None = None) -> list[RuntimeTaskState]:
        """Build states for every planned task, including unassigned records."""

        orders = {order.order_id: order for order in state.orders} if state else {}
        assignments = {assignment.task_id: assignment for assignment in plan.assignments}
        records = {record.task_id: record for record in plan.task_records}
        ordered_ids = [record.task_id for record in plan.task_records]
        ordered_ids.extend(
            assignment.task_id
            for assignment in plan.assignments
            if assignment.task_id not in records
        )
        task_states: list[RuntimeTaskState] = []
        for task_id in ordered_ids:
            record = records.get(task_id)
            assignment = assignments.get(task_id)
            order_id = (
                record.order_id
                if record is not None
                else assignment.order_id if assignment is not None else None
            )
            order = orders.get(str(order_id)) if order_id is not None else None
            release_time = (
                int(record.release_time)
                if record is not None
                else int(order.created_time) if order is not None else 0
            )
            assigned_robot = (
                assignment.robot_id
                if assignment is not None
                else record.assigned_robot if record is not None else None
            )
            pickup = (
                deepcopy(record.pickup)
                if record is not None
                else deepcopy(order.pickup_location) if order is not None else None
            )
            delivery = (
                deepcopy(record.delivery)
                if record is not None
                else deepcopy(order.delivery_location) if order is not None else None
            )
            deadline = (
                int(record.deadline)
                if record is not None
                else int(order.deadline) if order is not None else None
            )
            task_states.append(
                RuntimeTaskState(
                    task_id=task_id,
                    order_id=order_id,
                    assigned_robot_id=assigned_robot,
                    status=TaskStatus.ASSIGNED if assigned_robot else TaskStatus.CREATED,
                    phase="pending" if assigned_robot else "unassigned",
                    pickup_location=pickup,
                    delivery_location=delivery,
                    release_time=release_time,
                    metadata={
                        "deadline": deadline,
                        "release_time": release_time,
                        "created_time": release_time,
                        "wave_id": record.wave_id if record is not None else assignment.wave_id if assignment else None,
                        "planned_start_time": (
                            assignment.planned_start_time
                            if assignment is not None
                            else record.planned_start_time if record is not None else None
                        ),
                        "planned_end_time": (
                            assignment.planned_end_time
                            if assignment is not None
                            else record.planned_end_time if record is not None else None
                        ),
                    },
                )
            )
        return task_states


class RuntimeStateStore:
    """Mutable runtime state store."""

    def __init__(
        self,
        robot_states: list[RuntimeRobotState],
        task_states: list[RuntimeTaskState],
        active_plan: SchedulePlan | None = None,
        warehouse_state: WarehouseState | None = None,
    ):
        """Create store."""

        self.robots = {robot.robot_id: robot for robot in robot_states}
        self.tasks = {task.task_id: task for task in task_states}
        self.current_time = 0
        self.active_plan = deepcopy(active_plan)
        self.reservations: dict[str, object] = {}
        self.blocked_cells: set[tuple[int, int]] = set()
        self.charger_state: dict[str, dict[str, object]] = {}
        self.charging_episodes: list[dict[str, object]] = []
        if warehouse_state is not None:
            self.configure_chargers(warehouse_state)

    def configure_chargers(self, state: WarehouseState) -> None:
        """Register physical charging resources and their capacities."""

        self.charger_state = {}
        for charger in state.chargers:
            location = (int(charger.position.x), int(charger.position.y))
            self.charger_state[charger.charger_id] = {
                "charger_id": charger.charger_id,
                "position": location,
                "capacity": capacity_for(
                    state.warehouse_map.metadata,
                    "charger",
                    location,
                    1,
                ),
                "occupants": set(
                    [charger.occupied_by] if charger.occupied_by else []
                ),
                "external_occupied": ChargerStatus(charger.status) == ChargerStatus.OCCUPIED,
                "blocked_until": None,
            }

    def charging_resources_at(self, position: tuple[int, int], time_step: int) -> list[dict[str, object]]:
        """Return registered chargers at a position that are not externally blocked."""

        result = []
        for resource in self.charger_state.values():
            if tuple(resource.get("position", ())) != tuple(position):
                continue
            blocked_until = resource.get("blocked_until")
            externally_blocked = bool(resource.get("external_occupied"))
            if blocked_until is not None and int(time_step) >= int(blocked_until):
                resource["external_occupied"] = False
                resource["blocked_until"] = None
                externally_blocked = False
            if not externally_blocked:
                result.append(resource)
        return result

    def occupy_charger(self, charger_id: str, robot_id: str) -> bool:
        """Occupy one charger slot if capacity remains."""

        resource = self.charger_state.get(charger_id)
        if resource is None or bool(resource.get("external_occupied")):
            return False
        occupants = resource.setdefault("occupants", set())
        if not isinstance(occupants, set):
            occupants = set(occupants)
            resource["occupants"] = occupants
        if robot_id in occupants:
            return True
        if len(occupants) >= int(resource.get("capacity", 1)):
            return False
        occupants.add(robot_id)
        return True

    def release_charger(self, robot_id: str) -> None:
        """Release any charger slot held by a robot."""

        for resource in self.charger_state.values():
            occupants = resource.get("occupants")
            if isinstance(occupants, set):
                occupants.discard(robot_id)

    def block_charger(self, charger_id: str, until_time: int | None = None) -> bool:
        """Apply an external charger-occupied event."""

        resource = self.charger_state.get(charger_id)
        if resource is None:
            return False
        resource["external_occupied"] = True
        resource["blocked_until"] = until_time
        return True

    def block_cells(self, positions) -> list[tuple[int, int]]:
        """Persist newly closed runtime cells and return the cells added."""

        raw_positions = positions if isinstance(positions, list) else [positions]
        added: list[tuple[int, int]] = []
        for item in raw_positions:
            if isinstance(item, dict):
                x, y = item.get("x"), item.get("y")
            else:
                x, y = getattr(item, "x", None), getattr(item, "y", None)
            if x is None or y is None:
                continue
            cell = (int(x), int(y))
            if cell not in self.blocked_cells:
                self.blocked_cells.add(cell)
                added.append(cell)
        return added

    def is_cell_blocked(self, position) -> bool:
        """Return whether a runtime event has closed ``position``."""

        return (int(position.x), int(position.y)) in self.blocked_cells

    def apply_plan(
        self,
        plan: SchedulePlan,
        time_step: int,
        affected_task_ids: set[str] | None = None,
        affected_robot_ids: set[str] | None = None,
    ) -> None:
        """Atomically replace pending assignments after validated replanning."""

        scoped_tasks = (
            {item.task_id for item in plan.assignments}
            if affected_task_ids is None
            else set(affected_task_ids)
        )
        explicitly_scoped_robots = set(affected_robot_ids or ())
        scoped_robots = {
            item.robot_id
            for item in plan.assignments
            if item.task_id in scoped_tasks
        }
        scoped_robots.update(explicitly_scoped_robots)
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is not None and (
                egress.after_task_id in scoped_tasks
                or egress.robot_id in explicitly_scoped_robots
            ):
                scoped_robots.add(egress.robot_id)
        previous_scoped_robots = {
            robot.robot_id
            for robot in self.robots.values()
            if robot.current_task_id in scoped_tasks
        }
        reset_robot_ids = scoped_robots | previous_scoped_robots
        for robot in self.robots.values():
            if robot.status != RobotStatus.FAULT and robot.robot_id in reset_robot_ids:
                if robot.current_task_id in scoped_tasks:
                    robot.current_task_id = None
                robot.current_path_index = 0
                robot.blocked = False
                robot.metadata.pop("active_terminal_egress_id", None)
                robot.metadata.pop("completed_terminal_egress_id", None)
                robot.metadata.pop("terminal_egress_failure_reason", None)
                robot.metadata.pop("occupancy_released", None)
                if robot.current_task_id is None:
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
        egress_by_robot = {
            schedule.robot_id: schedule.terminal_egress
            for schedule in plan.robot_schedules
            if schedule.terminal_egress is not None
        }
        for robot_id in reset_robot_ids:
            robot = self.robots.get(robot_id)
            egress = egress_by_robot.get(robot_id)
            if (
                robot is None
                or robot.status == RobotStatus.FAULT
                or egress is None
                or int(egress.planned_end_time) < int(time_step)
                or robot.current_task_id is not None
            ):
                continue
            robot.status = RobotStatus.BUSY
            robot.task_phase = "terminal_egress_pending"
            robot.next_target = deepcopy(egress.destination_position)
            robot.metadata["active_terminal_egress_id"] = egress.egress_id
            robot.metadata["terminal_egress_status"] = "pending"
            robot.metadata["parking_bay_id"] = egress.destination_id
        self.current_time = time_step
        self.active_plan = deepcopy(plan)
        for robot_id in reset_robot_ids:
            self.reservations.pop(robot_id, None)
        replacement_reservations: dict[str, list[dict]] = {}
        for assignment in sorted(
            plan.assignments,
            key=lambda item: (
                item.planned_start_time or time_step,
                item.robot_id,
                item.task_id,
            ),
        ):
            if assignment.path is None or assignment.task_id not in scoped_tasks:
                continue
            bucket = replacement_reservations.setdefault(
                assignment.robot_id,
                [],
            )
            for step in assignment.path.path:
                payload = step.model_dump(mode="json")
                if bucket and bucket[-1] == payload:
                    continue
                bucket.append(payload)
        for robot_id in sorted(reset_robot_ids):
            egress = egress_by_robot.get(robot_id)
            if egress is None:
                continue
            bucket = replacement_reservations.setdefault(robot_id, [])
            for step in egress.path.path:
                if int(step.t) < int(time_step):
                    continue
                payload = step.model_dump(mode="json")
                if bucket and bucket[-1] == payload:
                    continue
                bucket.append(payload)
            bucket.sort(key=lambda item: int(item.get("t", 0)))
        self.reservations.update(replacement_reservations)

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
            metadata = robot.metadata if isinstance(robot.metadata, dict) else {}
            if (
                metadata.get("occupancy_released") is True
                and metadata.get("lifecycle_state")
                in {"off_map", "parked_outside_shared_space"}
            ):
                continue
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
                "dynamic_blocked_cell_count": len(self.blocked_cells),
                "dynamic_blocked_cells": [
                    {"x": x, "y": y} for x, y in sorted(self.blocked_cells)
                ],
            },
        )
