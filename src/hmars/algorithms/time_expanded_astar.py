"""Time-expanded A* planner with reservation table support."""

from __future__ import annotations

import heapq

from hmars.algorithms.path_planner import AStarPathPlanner
from hmars.algorithms.reservation_table import ReservationTable
from hmars.core.exceptions import PathNotFoundError, PathPlanningError
from hmars.core.models import PathStep, Position, Robot, RobotPath, Task, WarehouseMap
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class TimeExpandedAStarPlanner:
    """Plan paths in (x, y, t) space while respecting reservations."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        reservation_table: ReservationTable | None = None,
        max_time: int = 200,
        allow_wait: bool = True,
    ):
        """Create a time-expanded A* planner."""

        self.warehouse_map = warehouse_map
        self.reservation_table = reservation_table or ReservationTable()
        self.max_time = max_time
        self.allow_wait = allow_wait
        self.static_planner = AStarPathPlanner(warehouse_map)
        self.obstacles = {position_to_tuple(position) for position in warehouse_map.obstacles}

    def plan_positions(
        self,
        robot_id: str,
        start: Position,
        goal: Position,
        start_time: int = 0,
        goal_not_before: int | None = None,
        goal_hold_until: int | None = None,
        goal_hold_steps: int = 0,
    ) -> list[PathStep]:
        """Plan PathStep objects from start to goal in time-expanded space."""

        self.static_planner._validate_position(start, "start")
        self.static_planner._validate_position(goal, "goal")
        start_key = (start.x, start.y, start_time)
        planning_deadline = start_time + self.max_time
        goal_xy = position_to_tuple(goal)
        open_heap: list[tuple[int, int, tuple[int, int, int]]] = []
        heapq.heappush(open_heap, (manhattan_distance(start, goal), 0, start_key))
        came_from: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start_key: None}
        g_score: dict[tuple[int, int, int], int] = {start_key: 0}

        while open_heap:
            _, cost, current = heapq.heappop(open_heap)
            x, y, t = current
            if (
                (x, y) == goal_xy
                and (
                    goal_not_before is None
                    or t >= int(goal_not_before)
                )
                and self._goal_hold_available(
                    robot_id,
                    goal,
                    t,
                    goal_hold_until=goal_hold_until,
                    goal_hold_steps=goal_hold_steps,
                )
            ):
                return self._reconstruct_steps(came_from, current)
            if t >= planning_deadline:
                continue
            for nx, ny in self._neighbors((x, y)):
                nt = t + 1
                next_position = Position(x=nx, y=ny)
                current_position = Position(x=x, y=y)
                if self.reservation_table.is_vertex_reserved(next_position, nt, ignore_robot_id=robot_id):
                    continue
                if self.reservation_table.is_edge_reserved(current_position, next_position, nt, ignore_robot_id=robot_id):
                    continue
                if self.reservation_table.is_constrained(robot_id, next_position, nt, current_position):
                    continue
                next_state = (nx, ny, nt)
                tentative = cost + 1
                if tentative >= g_score.get(next_state, 10**9):
                    continue
                came_from[next_state] = current
                g_score[next_state] = tentative
                priority = tentative + manhattan_distance(next_position, goal)
                heapq.heappush(open_heap, (priority, tentative, next_state))

        raise PathNotFoundError(
            f"No time-expanded path found for {robot_id} from {(start.x, start.y)} to {goal_xy}"
        )

    def plan_task_path(
        self,
        robot: Robot,
        task: Task,
        start_time: int = 0,
        *,
        goal_hold_until: int | None = None,
        goal_hold_steps: int = 0,
    ) -> RobotPath:
        """Plan robot to pickup and then pickup to delivery with continuous time."""

        first_leg = self.plan_positions(robot.robot_id, robot.position, task.pickup_location, start_time)
        second_start = first_leg[-1].t
        second_leg = self.plan_positions(
            robot.robot_id,
            task.pickup_location,
            task.delivery_location,
            second_start,
            goal_hold_until=goal_hold_until,
            goal_hold_steps=goal_hold_steps,
        )
        steps = first_leg + second_leg[1:]
        return RobotPath(
            robot_id=robot.robot_id,
            path=steps,
            distance=max(0, len(steps) - 1),
            estimated_time=max(0, steps[-1].t - steps[0].t) if steps else 0,
            congestion_risk=self.static_planner._calculate_congestion_risk([step.position for step in steps]),
        )

    def _goal_hold_available(
        self,
        robot_id: str,
        goal: Position,
        arrival_time: int,
        *,
        goal_hold_until: int | None,
        goal_hold_steps: int,
    ) -> bool:
        """Require a safe finite dwell after arrival before accepting a goal."""

        hold_end = max(
            int(arrival_time) + max(0, int(goal_hold_steps)),
            int(goal_hold_until)
            if goal_hold_until is not None
            else int(arrival_time),
        )
        return all(
            not self.reservation_table.is_vertex_reserved(
                goal,
                time_step,
                ignore_robot_id=robot_id,
            )
            for time_step in range(int(arrival_time) + 1, hold_end + 1)
        )

    def _neighbors(self, key: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = key
        moves = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        if self.allow_wait:
            moves.append((x, y))
        return [
            (nx, ny)
            for nx, ny in moves
            if 0 <= nx < self.warehouse_map.width
            and 0 <= ny < self.warehouse_map.height
            and (nx, ny) not in self.obstacles
        ]

    def _reconstruct_steps(
        self,
        came_from: dict[tuple[int, int, int], tuple[int, int, int] | None],
        current: tuple[int, int, int],
    ) -> list[PathStep]:
        states = [current]
        while came_from[current] is not None:
            current = came_from[current]
            states.append(current)
        states.reverse()
        return [PathStep(t=t, position=Position(x=x, y=y)) for x, y, t in states]
