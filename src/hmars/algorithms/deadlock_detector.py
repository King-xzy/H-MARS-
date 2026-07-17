"""Deadlock risk detection for planned H-MARS robot paths."""

from __future__ import annotations

from collections import defaultdict

from hmars.core.models import Position, RobotPath, WarehouseMap
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class DeadlockDetector:
    """Detect engineering deadlock risk patterns from planned paths."""

    def __init__(self, warehouse_map: WarehouseMap | None = None):
        """Create a deadlock detector."""

        self.warehouse_map = warehouse_map

    def detect_wait_cycles(self, paths: list[RobotPath]) -> list[dict[str, object]]:
        """Detect robots waiting near other robots for consecutive time steps."""

        risks: list[dict[str, object]] = []
        for path in paths:
            waits = []
            for previous, current in zip(path.path, path.path[1:]):
                if previous.position == current.position:
                    nearby = self._nearby_robots(paths, path.robot_id, current.position, current.t)
                    if nearby:
                        waits.append((current.t, current.position, nearby))
            if len(waits) >= 2:
                risks.append(
                    {
                        "risk_type": "wait_cycle",
                        "robot_id": path.robot_id,
                        "time_steps": [time for time, _, _ in waits],
                        "nearby_robot_ids": sorted({robot for _, _, robots in waits for robot in robots}),
                        "description": f"Robot {path.robot_id} waits near other robots for {len(waits)} steps.",
                    }
                )
        return risks

    def detect_opposite_direction_in_aisle(self, paths: list[RobotPath]) -> list[dict[str, object]]:
        """Detect opposite-direction movement inside narrow aisles."""

        if self.warehouse_map is None:
            return []
        risks: list[dict[str, object]] = []
        aisle_sets = [{position_to_tuple(p) for p in aisle} for aisle in self.warehouse_map.narrow_aisles]
        for aisle_index, aisle in enumerate(aisle_sets):
            for time_step in _time_range(paths):
                moves = []
                for path in paths:
                    prev_position = _position_at(path, time_step - 1)
                    curr_position = _position_at(path, time_step)
                    if prev_position is None or curr_position is None:
                        continue
                    prev_key = position_to_tuple(prev_position)
                    curr_key = position_to_tuple(curr_position)
                    if prev_key in aisle and curr_key in aisle and prev_key != curr_key:
                        moves.append((path.robot_id, prev_key, curr_key))
                for index, move in enumerate(moves):
                    for other in moves[index + 1 :]:
                        if move[1] == other[2] and move[2] == other[1]:
                            risks.append(
                                {
                                    "risk_type": "opposite_direction_aisle",
                                    "robot_ids": sorted([move[0], other[0]]),
                                    "time_step": time_step,
                                    "aisle_index": aisle_index,
                                    "description": "Robots move in opposite directions inside a narrow aisle.",
                                }
                            )
        return risks

    def detect_local_blocking_clusters(self, paths: list[RobotPath]) -> list[dict[str, object]]:
        """Detect dense local robot clusters that may block progress."""

        risks: list[dict[str, object]] = []
        for time_step in _time_range(paths):
            positions = [
                (path.robot_id, position)
                for path in paths
                for position in [_position_at(path, time_step)]
                if position is not None
            ]
            for robot_id, position in positions:
                cluster = [
                    other_id
                    for other_id, other_position in positions
                    if other_id != robot_id and manhattan_distance(position, other_position) <= 2
                ]
                if len(cluster) >= 3:
                    risks.append(
                        {
                            "risk_type": "local_blocking_cluster",
                            "center_robot_id": robot_id,
                            "nearby_robot_ids": sorted(cluster),
                            "time_step": time_step,
                            "position": {"x": position.x, "y": position.y},
                            "description": f"Local cluster around {robot_id} at time {time_step}.",
                        }
                    )
                    break
        return risks

    def detect_deadlock_risks(self, paths: list[RobotPath]) -> dict[str, object]:
        """Run all deadlock risk detectors."""

        wait_cycles = self.detect_wait_cycles(paths)
        opposite = self.detect_opposite_direction_in_aisle(paths)
        clusters = self.detect_local_blocking_clusters(paths)
        risk_count = len(wait_cycles) + len(opposite) + len(clusters)
        severity = len(wait_cycles) * 1.5 + len(opposite) * 2.0 + len(clusters) * 1.2
        return {
            "wait_cycles": wait_cycles,
            "opposite_direction_risks": opposite,
            "local_blocking_clusters": clusters,
            "deadlock_risk_count": risk_count,
            "severity_score": round(severity, 4),
        }

    def _nearby_robots(
        self,
        paths: list[RobotPath],
        robot_id: str,
        position: Position,
        time_step: int,
    ) -> list[str]:
        nearby = []
        for path in paths:
            if path.robot_id == robot_id:
                continue
            other = _position_at(path, time_step)
            if other is not None and manhattan_distance(position, other) <= 2:
                nearby.append(path.robot_id)
        return nearby


def _time_range(paths: list[RobotPath]) -> range:
    max_time = max((step.t for path in paths for step in path.path), default=-1)
    return range(max_time + 1)


def _position_at(robot_path: RobotPath, time_step: int) -> Position | None:
    if time_step < 0 or not robot_path.path:
        return None
    for step in robot_path.path:
        if step.t == time_step:
            return step.position
    return None
