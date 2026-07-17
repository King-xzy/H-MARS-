"""Traffic conflict detection for planned H-MARS robot paths."""

from __future__ import annotations

from collections import defaultdict

from hmars.core.models import Charger, Conflict, Position, RobotPath, WarehouseMap
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class ConflictDetector:
    """Detect vertex, edge, narrow-aisle, charger, and workstation conflicts."""

    def __init__(self, warehouse_map: WarehouseMap | None = None):
        """Create a conflict detector with optional warehouse topology."""

        self.warehouse_map = warehouse_map

    def detect_vertex_conflicts(self, paths: list[RobotPath]) -> list[Conflict]:
        """Detect robots occupying the same vertex at the same time."""

        conflicts: list[Conflict] = []
        shared_resource_cells: set[tuple[int, int]] = set()
        if self.warehouse_map is not None:
            shared_resource_cells = {
                position_to_tuple(position)
                for position in (
                    self.warehouse_map.workstations
                    + self.warehouse_map.delivery_points
                    + self.warehouse_map.charging_zones
                )
            }
        for time_step in _time_range(paths):
            positions: dict[tuple[int, int], list[str]] = defaultdict(list)
            for path in paths:
                position = _position_at(path, time_step)
                if position is not None:
                    positions[position_to_tuple(position)].append(path.robot_id)
            for key, robot_ids in positions.items():
                capacity = 2 if key in shared_resource_cells else 1
                if len(set(robot_ids)) > capacity:
                    conflicts.append(
                        Conflict(
                            conflict_id=f"vertex_{time_step}_{key[0]}_{key[1]}",
                            conflict_type="vertex",
                            robot_ids=sorted(robot_ids),
                            time_step=time_step,
                            position=Position(x=key[0], y=key[1]),
                            description=f"Vertex conflict at {key} time {time_step}: robots {sorted(robot_ids)}.",
                        )
                    )
        return conflicts

    def detect_edge_conflicts(self, paths: list[RobotPath]) -> list[Conflict]:
        """Detect robots swapping positions on the same edge at the same time."""

        conflicts: list[Conflict] = []
        for time_step in _time_range(paths):
            edges: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
            for path in paths:
                prev_position = _position_at(path, time_step - 1)
                curr_position = _position_at(path, time_step)
                if prev_position is None or curr_position is None:
                    continue
                edge = (position_to_tuple(prev_position), position_to_tuple(curr_position))
                if edge[0] == edge[1]:
                    continue
                reverse = (edge[1], edge[0])
                if reverse in edges and edges[reverse] != path.robot_id:
                    other_robot = edges[reverse]
                    conflicts.append(
                        Conflict(
                            conflict_id=f"edge_{time_step}_{path.robot_id}_{other_robot}",
                            conflict_type="edge",
                            robot_ids=sorted([path.robot_id, other_robot]),
                            time_step=time_step,
                            position=curr_position,
                            description=f"Edge conflict at time {time_step}: {path.robot_id} and {other_robot} swap {edge}.",
                        )
                    )
                edges[edge] = path.robot_id
        return conflicts

    def detect_narrow_aisle_conflicts(self, paths: list[RobotPath]) -> list[Conflict]:
        """Detect simultaneous or opposite-direction narrow aisle usage."""

        if self.warehouse_map is None:
            return []
        conflicts: list[Conflict] = []
        aisle_sets = [
            {position_to_tuple(position) for position in aisle}
            for aisle in self.warehouse_map.narrow_aisles
        ]
        for aisle_index, aisle_cells in enumerate(aisle_sets):
            for time_step in _time_range(paths):
                occupants = []
                for path in paths:
                    position = _position_at(path, time_step)
                    if position is not None and position_to_tuple(position) in aisle_cells:
                        occupants.append((path.robot_id, position))
                if len(occupants) > 1:
                    close_robots: set[str] = set()
                    for index, (robot_id, position) in enumerate(occupants):
                        for other_id, other_position in occupants[index + 1 :]:
                            if manhattan_distance(position, other_position) <= 1:
                                close_robots.update({robot_id, other_id})
                    if close_robots:
                        conflicts.append(
                            Conflict(
                                conflict_id=f"narrow_aisle_{aisle_index}_{time_step}",
                                conflict_type="narrow_aisle",
                                robot_ids=sorted(close_robots),
                                time_step=time_step,
                                position=occupants[0][1],
                                description=(
                                    f"Narrow aisle {aisle_index} has robots within one cell at time {time_step}: "
                                    f"{sorted(close_robots)}."
                                ),
                            )
                        )
                conflicts.extend(self._detect_opposite_direction_in_aisle(paths, aisle_index, aisle_cells, time_step))
        return conflicts

    def detect_charger_zone_conflicts(
        self,
        paths: list[RobotPath],
        chargers: list[Charger] | None = None,
    ) -> list[Conflict]:
        """Detect multiple robots entering the same charger zone at the same time."""

        charger_positions = set()
        if chargers:
            charger_positions.update(position_to_tuple(charger.position) for charger in chargers)
        if self.warehouse_map is not None:
            charger_positions.update(position_to_tuple(position) for position in self.warehouse_map.charging_zones)
        conflicts: list[Conflict] = []
        for time_step in _time_range(paths):
            for charger_key in charger_positions:
                occupants = []
                charger_position = Position(x=charger_key[0], y=charger_key[1])
                for path in paths:
                    position = _position_at(path, time_step)
                    if position is not None and manhattan_distance(position, charger_position) <= 1:
                        occupants.append(path.robot_id)
                if len(occupants) > 1:
                    conflicts.append(
                        Conflict(
                            conflict_id=f"charger_zone_{time_step}_{charger_key[0]}_{charger_key[1]}",
                            conflict_type="charger_zone",
                            robot_ids=sorted(occupants),
                            time_step=time_step,
                            position=charger_position,
                            description=f"Charger zone congestion near {charger_key} at time {time_step}: {sorted(occupants)}.",
                        )
                    )
        return conflicts

    def detect_workstation_congestion(self, paths: list[RobotPath]) -> list[Conflict]:
        """Detect congestion near workstations or delivery points."""

        if self.warehouse_map is None:
            return []
        targets = list(self.warehouse_map.workstations) + list(self.warehouse_map.delivery_points)
        conflicts: list[Conflict] = []
        for time_step in _time_range(paths):
            for target in targets:
                occupants = []
                for path in paths:
                    position = _position_at(path, time_step)
                    if position is not None and manhattan_distance(position, target) <= 1:
                        occupants.append(path.robot_id)
                if len(occupants) > 2:
                    conflicts.append(
                        Conflict(
                            conflict_id=f"workstation_congestion_{time_step}_{target.x}_{target.y}",
                            conflict_type="workstation_congestion",
                            robot_ids=sorted(occupants),
                            time_step=time_step,
                            position=target,
                            description=f"Workstation/delivery congestion near ({target.x}, {target.y}) at time {time_step}.",
                        )
                    )
        return conflicts

    def detect_all(self, paths: list[RobotPath], chargers: list[Charger] | None = None) -> dict[str, object]:
        """Run all supported conflict detectors and return a structured summary."""

        vertex = self.detect_vertex_conflicts(paths)
        edge = self.detect_edge_conflicts(paths)
        narrow = self.detect_narrow_aisle_conflicts(paths)
        charger = self.detect_charger_zone_conflicts(paths, chargers)
        workstation = self.detect_workstation_congestion(paths)
        all_conflicts = vertex + edge + narrow + charger + workstation
        severity_score = (
            len(vertex) * 2.0
            + len(edge) * 2.5
            + len(narrow) * 2.0
            + len(charger) * 1.5
            + len(workstation) * 1.0
        )
        return {
            "vertex_conflicts": vertex,
            "edge_conflicts": edge,
            "narrow_aisle_conflicts": narrow,
            "charger_zone_conflicts": charger,
            "workstation_congestion": workstation,
            "all_conflicts": all_conflicts,
            "conflict_count": len(all_conflicts),
            "severity_score": round(severity_score, 4),
        }

    def _detect_opposite_direction_in_aisle(
        self,
        paths: list[RobotPath],
        aisle_index: int,
        aisle_cells: set[tuple[int, int]],
        time_step: int,
    ) -> list[Conflict]:
        conflicts: list[Conflict] = []
        moves = []
        for path in paths:
            prev_position = _position_at(path, time_step - 1)
            curr_position = _position_at(path, time_step)
            if prev_position is None or curr_position is None:
                continue
            prev_key = position_to_tuple(prev_position)
            curr_key = position_to_tuple(curr_position)
            if prev_key in aisle_cells and curr_key in aisle_cells and prev_key != curr_key:
                moves.append((path.robot_id, prev_key, curr_key, curr_position))
        for index, move in enumerate(moves):
            for other in moves[index + 1 :]:
                if move[1] == other[2] and move[2] == other[1]:
                    conflicts.append(
                        Conflict(
                            conflict_id=f"narrow_aisle_opposite_{aisle_index}_{time_step}_{move[0]}_{other[0]}",
                            conflict_type="narrow_aisle_opposite",
                            robot_ids=sorted([move[0], other[0]]),
                            time_step=time_step,
                            position=move[3],
                            description=f"Opposite-direction movement in narrow aisle {aisle_index} at time {time_step}.",
                        )
                    )
        return conflicts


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
