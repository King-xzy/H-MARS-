"""Basic Conflict-Based Search planner for H-MARS MAPF."""

from __future__ import annotations

import heapq
from copy import deepcopy
from dataclasses import dataclass, field

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import Charger, Conflict, Position, Robot, RobotPath, ScheduleAssignment, SchedulePlan, Task, WarehouseMap
from hmars.utils.geometry import position_to_tuple


@dataclass(order=True)
class _CBSNode:
    """Priority-queue node for CBS search."""

    cost: float
    sequence: int
    constraints: ReservationTable = field(compare=False)
    paths: dict[str, RobotPath] = field(compare=False)
    violations: list[str] = field(default_factory=list, compare=False)


class CBSPlanner:
    """Run a bounded CBS search with prioritized MAPF fallback."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        max_iterations: int = 100,
        max_time: int = 200,
        allow_wait: bool = True,
        movement_energy_rate_per_edge: float = 0.2,
        terminal_dwell_steps: int = 2,
        chargers: list[Charger] | None = None,
    ):
        """Create a CBS planner."""

        self.warehouse_map = warehouse_map
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.allow_wait = allow_wait
        self.movement_energy_rate_per_edge = max(
            0.0,
            float(movement_energy_rate_per_edge),
        )
        self.terminal_dwell_steps = max(0, int(terminal_dwell_steps))
        self.chargers = chargers

    def plan_for_assignments(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
    ) -> SchedulePlan:
        """Plan paths with a basic CBS constraint tree."""

        if _has_charging_actions(plan):
            return self._fallback(
                plan,
                robots,
                tasks,
                0,
                "CBS native planner does not model charging actions",
            )

        robots_by_id = {robot.robot_id: robot for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        initial_constraints = ReservationTable()
        initial_constraints.configure_narrow_aisles(self.warehouse_map)
        initial_paths = self._plan_all_independent(plan.assignments, robots_by_id, tasks_by_id, initial_constraints)
        if not initial_paths:
            return self._fallback(plan, robots, tasks, 0, "CBS could not build any initial paths")

        queue: list[_CBSNode] = []
        sequence = 0
        heapq.heappush(
            queue,
            _CBSNode(
                cost=calculate_total_cost(list(initial_paths.values())),
                sequence=sequence,
                constraints=initial_constraints,
                paths=initial_paths,
            ),
        )
        iterations = 0
        while queue and iterations < self.max_iterations:
            iterations += 1
            node = heapq.heappop(queue)
            conflict = detect_first_conflict(
                list(node.paths.values()),
                self.warehouse_map,
            )
            if conflict is None:
                return self._write_paths_to_plan(plan, node.paths, iterations, fallback_used=False)
            branch_robot_ids = (
                conflict.robot_ids
                if conflict.conflict_type == "narrow_aisle_capacity"
                else conflict.robot_ids[:2]
            )
            for robot_id in branch_robot_ids:
                child_constraints = node.constraints.clone()
                if conflict.conflict_type == "edge":
                    payload = conflict.description.split("|")
                    if len(payload) == 4:
                        child_constraints.add_edge_constraint(
                            robot_id,
                            Position(x=int(payload[0]), y=int(payload[1])),
                            Position(x=int(payload[2]), y=int(payload[3])),
                            conflict.time_step,
                        )
                    elif conflict.position is not None:
                        child_constraints.add_vertex_constraint(robot_id, conflict.position, conflict.time_step)
                elif conflict.conflict_type == "narrow_aisle_capacity":
                    aisle_index = _narrow_aisle_index(conflict)
                    if aisle_index is None:
                        continue
                    for position in self.warehouse_map.narrow_aisles[aisle_index]:
                        child_constraints.add_vertex_constraint(
                            robot_id,
                            position,
                            conflict.time_step,
                        )
                elif conflict.position is not None:
                    child_constraints.add_vertex_constraint(robot_id, conflict.position, conflict.time_step)

                child_paths = dict(node.paths)
                assignment = next((item for item in plan.assignments if item.robot_id == robot_id), None)
                if assignment is None:
                    continue
                robot = robots_by_id.get(assignment.robot_id)
                task = tasks_by_id.get(assignment.task_id)
                if robot is None or task is None:
                    continue
                try:
                    replanned = TimeExpandedAStarPlanner(
                        self.warehouse_map,
                        reservation_table=child_constraints,
                        max_time=self.max_time,
                        allow_wait=self.allow_wait,
                    ).plan_task_path(robot, task, start_time=0)
                except PathPlanningError:
                    continue
                child_paths[robot_id] = replanned
                sequence += 1
                heapq.heappush(
                    queue,
                    _CBSNode(
                        cost=calculate_total_cost(list(child_paths.values())),
                        sequence=sequence,
                        constraints=child_constraints,
                        paths=child_paths,
                    ),
                )

        return self._fallback(plan, robots, tasks, iterations, "CBS exceeded max iterations or exhausted nodes")

    def _plan_all_independent(
        self,
        assignments: list[ScheduleAssignment],
        robots_by_id: dict[str, Robot],
        tasks_by_id: dict[str, Task],
        constraints: ReservationTable,
    ) -> dict[str, RobotPath]:
        paths: dict[str, RobotPath] = {}
        for assignment in assignments:
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None or task is None:
                continue
            try:
                paths[assignment.robot_id] = TimeExpandedAStarPlanner(
                    self.warehouse_map,
                    reservation_table=constraints,
                    max_time=self.max_time,
                    allow_wait=self.allow_wait,
                ).plan_task_path(robot, task, start_time=0)
            except PathPlanningError:
                continue
        return paths

    def _write_paths_to_plan(
        self,
        plan: SchedulePlan,
        paths: dict[str, RobotPath],
        iterations: int,
        fallback_used: bool,
    ) -> SchedulePlan:
        planned_plan = deepcopy(plan)
        for assignment in planned_plan.assignments:
            assignment.path = paths.get(assignment.robot_id)
        path_values = [assignment.path for assignment in planned_plan.assignments if assignment.path is not None]
        planned_plan.metrics.update(
            {
                "planner_name": "cbs",
                "cbs_iterations": iterations,
                "conflict_count": count_conflicts(
                    path_values,
                    self.warehouse_map,
                ),
                "narrow_aisle_group_count": len(
                    self.warehouse_map.narrow_aisles
                ),
                "fallback_used": fallback_used,
                "path_planned_count": len(path_values),
                "path_failed_count": len(planned_plan.assignments) - len(path_values),
                "total_path_distance": round(calculate_total_cost(path_values), 4),
                "max_path_time": max((path.estimated_time for path in path_values), default=0),
            }
        )
        planned_plan.explanation = (
            f"{planned_plan.explanation} CBS planned {len(path_values)} paths in {iterations} iterations."
        ).strip()
        return planned_plan

    def _fallback(self, plan: SchedulePlan, robots: list[Robot], tasks: list[Task], iterations: int, reason: str) -> SchedulePlan:
        fallback = PrioritizedMAPFPlanner(
            self.warehouse_map,
            max_time=self.max_time,
            allow_wait=self.allow_wait,
            movement_energy_rate_per_edge=(
                self.movement_energy_rate_per_edge
            ),
            terminal_dwell_steps=self.terminal_dwell_steps,
            chargers=self.chargers,
        ).plan_for_assignments(plan, robots, tasks)
        fallback.metrics.update(
            {
                "planner_name": "cbs",
                "cbs_iterations": iterations,
                "conflict_count": count_conflicts(
                    [a.path for a in fallback.assignments if a.path is not None],
                    self.warehouse_map,
                ),
                "narrow_aisle_group_count": len(
                    self.warehouse_map.narrow_aisles
                ),
                "fallback_used": True,
                "fallback_reason": reason,
            }
        )
        fallback.violations.append(f"cbs_fallback:{reason}")
        fallback.explanation = f"{fallback.explanation} CBS fallback used: {reason}."
        return fallback


def _has_charging_actions(plan: SchedulePlan) -> bool:
    return any(
        schedule.charging_actions
        for schedule in plan.robot_schedules
    )


def detect_first_conflict(
    paths: list[RobotPath],
    warehouse_map: WarehouseMap | None = None,
) -> Conflict | None:
    """Return the first vertex, edge, or logical aisle conflict."""

    horizon = max((path.path[-1].t for path in paths if path.path), default=-1)
    for time_step in range(horizon + 1):
        occupied: dict[tuple[int, int], str] = {}
        edges: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
        for robot_path in paths:
            current = _position_at(robot_path, time_step)
            if current is None:
                continue
            current_key = position_to_tuple(current)
            if current_key in occupied:
                return Conflict(
                    conflict_id=f"conflict_vertex_{time_step}_{robot_path.robot_id}_{occupied[current_key]}",
                    conflict_type="vertex",
                    robot_ids=[robot_path.robot_id, occupied[current_key]],
                    time_step=time_step,
                    position=current,
                    description="Two robots occupy the same vertex.",
                )
            occupied[current_key] = robot_path.robot_id
            previous = _position_at(robot_path, time_step - 1)
            if previous is not None:
                edge = (position_to_tuple(previous), current_key)
                reverse = (current_key, position_to_tuple(previous))
                if reverse in edges:
                    return Conflict(
                        conflict_id=f"conflict_edge_{time_step}_{robot_path.robot_id}_{edges[reverse]}",
                        conflict_type="edge",
                        robot_ids=[robot_path.robot_id, edges[reverse]],
                        time_step=time_step,
                        position=current,
                        description=f"{edge[0][0]}|{edge[0][1]}|{edge[1][0]}|{edge[1][1]}",
                    )
                edges[edge] = robot_path.robot_id
        narrow_conflict = _detect_narrow_aisle_conflict_at(
            paths,
            time_step,
            warehouse_map,
        )
        if narrow_conflict is not None:
            return narrow_conflict
    return None


def count_conflicts(
    paths: list[RobotPath],
    warehouse_map: WarehouseMap | None = None,
) -> int:
    """Count conflicts by repeatedly scanning time steps."""

    count = 0
    horizon = max((path.path[-1].t for path in paths if path.path), default=-1)
    for time_step in range(horizon + 1):
        vertices: dict[tuple[int, int], str] = {}
        edges: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
        for robot_path in paths:
            current = _position_at(robot_path, time_step)
            if current is None:
                continue
            key = position_to_tuple(current)
            if key in vertices:
                count += 1
            vertices[key] = robot_path.robot_id
            previous = _position_at(robot_path, time_step - 1)
            if previous is not None:
                edge = (position_to_tuple(previous), key)
                if (key, position_to_tuple(previous)) in edges:
                    count += 1
                edges[edge] = robot_path.robot_id
        if _detect_narrow_aisle_conflict_at(
            paths,
            time_step,
            warehouse_map,
        ) is not None:
            count += 1
    return count


def calculate_total_cost(paths: list[RobotPath]) -> float:
    """Return total path distance cost."""

    return float(sum(path.distance for path in paths if path is not None))


def _position_at(robot_path: RobotPath, time_step: int) -> Position | None:
    if time_step < 0 or not robot_path.path:
        return None
    for step in robot_path.path:
        if step.t == time_step:
            return step.position
    if time_step > robot_path.path[-1].t:
        return robot_path.path[-1].position
    return None


def _detect_narrow_aisle_conflict_at(
    paths: list[RobotPath],
    time_step: int,
    warehouse_map: WarehouseMap | None,
) -> Conflict | None:
    if warehouse_map is None:
        return None
    positions = {
        path.robot_id: current
        for path in paths
        if (current := _position_at(path, time_step)) is not None
    }
    raw_capacities = warehouse_map.metadata.get(
        "narrow_aisle_capacities",
        {},
    )
    if not isinstance(raw_capacities, dict):
        raw_capacities = {}
    for aisle_index, aisle in enumerate(warehouse_map.narrow_aisles):
        cells = {position_to_tuple(position) for position in aisle}
        occupants = sorted(
            robot_id
            for robot_id, position in positions.items()
            if position_to_tuple(position) in cells
        )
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
        if len(occupants) <= capacity:
            continue
        minimal_conflict = occupants[: capacity + 1]
        representative = positions[minimal_conflict[0]]
        return Conflict(
            conflict_id=(
                f"conflict_narrow_aisle_{aisle_index}_{time_step}_"
                + "_".join(minimal_conflict)
            ),
            conflict_type="narrow_aisle_capacity",
            robot_ids=minimal_conflict,
            time_step=time_step,
            position=representative,
            description=(
                f"narrow_aisle_index={aisle_index};capacity={capacity};"
                f"occupancy={len(occupants)}"
            ),
        )
    return None


def _narrow_aisle_index(conflict: Conflict) -> int | None:
    prefix = "narrow_aisle_index="
    for part in str(conflict.description).split(";"):
        if not part.startswith(prefix):
            continue
        try:
            return int(part[len(prefix) :])
        except (TypeError, ValueError):
            return None
    return None
