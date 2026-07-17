"""Static A* path planning on the H-MARS warehouse grid."""

from __future__ import annotations

import heapq

from hmars.core.exceptions import PathNotFoundError, PathPlanningError
from hmars.core.models import PathStep, Position, Robot, RobotPath, Task, WarehouseMap
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class AStarPathPlanner:
    """Plan obstacle-aware single-robot paths with A*."""

    def __init__(self, warehouse_map: WarehouseMap):
        """Create an A* planner for one warehouse map."""

        self.warehouse_map = warehouse_map
        self.obstacles = {position_to_tuple(position) for position in warehouse_map.obstacles}
        self.congestion_zones = {position_to_tuple(position) for position in warehouse_map.congestion_zones}

    def plan_positions(self, start: Position, goal: Position) -> list[Position]:
        """Plan a position path from start to goal using Manhattan A*."""

        self._validate_position(start, "start")
        self._validate_position(goal, "goal")
        start_key = position_to_tuple(start)
        goal_key = position_to_tuple(goal)
        if start_key in self.obstacles:
            raise PathPlanningError(f"Start position is blocked: {start_key}")
        if goal_key in self.obstacles:
            raise PathPlanningError(f"Goal position is blocked: {goal_key}")

        open_heap: list[tuple[int, int, tuple[int, int]]] = []
        heapq.heappush(open_heap, (manhattan_distance(start, goal), 0, start_key))
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_key: None}
        g_score: dict[tuple[int, int], int] = {start_key: 0}

        while open_heap:
            _, current_cost, current = heapq.heappop(open_heap)
            if current == goal_key:
                return self._reconstruct_positions(came_from, current)
            if current_cost > g_score[current]:
                continue
            for neighbor in self._neighbors(current):
                tentative = current_cost + 1
                if tentative >= g_score.get(neighbor, 10**9):
                    continue
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                priority = tentative + manhattan_distance(Position(x=neighbor[0], y=neighbor[1]), goal)
                heapq.heappush(open_heap, (priority, tentative, neighbor))

        raise PathNotFoundError(f"No A* path found from {start_key} to {goal_key}")

    def plan_robot_path(
        self,
        robot_id: str,
        start: Position,
        goal: Position,
        start_time: int = 0,
    ) -> RobotPath:
        """Plan a RobotPath for one start-goal pair."""

        positions = self.plan_positions(start, goal)
        steps = [PathStep(t=start_time + index, position=position) for index, position in enumerate(positions)]
        return RobotPath(
            robot_id=robot_id,
            path=steps,
            distance=max(0, len(positions) - 1),
            estimated_time=max(0, len(positions) - 1),
            congestion_risk=self._calculate_congestion_risk(positions),
        )

    def plan_task_path(self, robot: Robot, task: Task, start_time: int = 0) -> RobotPath:
        """Plan robot to pickup and then pickup to delivery as one RobotPath."""

        first_leg = self.plan_positions(robot.position, task.pickup_location)
        second_leg = self.plan_positions(task.pickup_location, task.delivery_location)
        positions = first_leg + second_leg[1:]
        steps = [PathStep(t=start_time + index, position=position) for index, position in enumerate(positions)]
        return RobotPath(
            robot_id=robot.robot_id,
            path=steps,
            distance=max(0, len(positions) - 1),
            estimated_time=max(0, len(positions) - 1),
            congestion_risk=self._calculate_congestion_risk(positions),
        )

    def _validate_position(self, position: Position, label: str) -> None:
        if not (0 <= position.x < self.warehouse_map.width and 0 <= position.y < self.warehouse_map.height):
            raise PathPlanningError(f"{label} position out of bounds: ({position.x}, {position.y})")

    def _neighbors(self, key: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = key
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [
            (nx, ny)
            for nx, ny in candidates
            if 0 <= nx < self.warehouse_map.width
            and 0 <= ny < self.warehouse_map.height
            and (nx, ny) not in self.obstacles
        ]

    def _reconstruct_positions(
        self,
        came_from: dict[tuple[int, int], tuple[int, int] | None],
        current: tuple[int, int],
    ) -> list[Position]:
        path = [current]
        while came_from[current] is not None:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return [Position(x=x, y=y) for x, y in path]

    def _calculate_congestion_risk(self, positions: list[Position]) -> float:
        if not positions:
            return 0.0
        congested = sum(position_to_tuple(position) in self.congestion_zones for position in positions)
        return round(congested / len(positions), 4)
