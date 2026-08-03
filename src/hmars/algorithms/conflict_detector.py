"""Traffic conflict detection for planned H-MARS robot paths."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

from hmars.core.models import Charger, Conflict, Position, RobotPath, WarehouseMap
from hmars.core.resource_capacity import resource_capacity_map
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class ConflictDetector:
    """Detect vertex, edge, narrow-aisle, charger, and workstation conflicts."""

    def __init__(self, warehouse_map: WarehouseMap | None = None):
        """Create a conflict detector with optional warehouse topology."""

        self.warehouse_map = warehouse_map

    def detect_vertex_conflicts(
        self,
        paths: list[RobotPath],
        chargers: list[Charger] | None = None,
    ) -> list[Conflict]:
        """Detect robots occupying the same vertex at the same time."""

        conflicts: list[Conflict] = []
        capacities, resource_types = resource_capacity_map(
            self.warehouse_map,
            chargers or (),
        )
        for time_step in _time_range(paths):
            positions: dict[tuple[int, int], list[str]] = defaultdict(list)
            for path in paths:
                position = _position_at(path, time_step)
                if position is not None:
                    positions[position_to_tuple(position)].append(path.robot_id)
            for key, robot_ids in positions.items():
                capacity = capacities.get(key, 1)
                if len(set(robot_ids)) > capacity:
                    resource_type = resource_types.get(key)
                    conflicts.append(
                        Conflict(
                            conflict_id=f"vertex_{time_step}_{key[0]}_{key[1]}",
                            conflict_type=(
                                "resource_capacity"
                                if resource_type is not None
                                else "vertex"
                            ),
                            robot_ids=sorted(robot_ids),
                            time_step=time_step,
                            position=Position(x=key[0], y=key[1]),
                            description=(
                                f"Occupancy at {key} time {time_step} exceeds "
                                f"{resource_type or 'vertex'} capacity {capacity}: "
                                f"robots {sorted(robot_ids)}."
                            ),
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
        """Detect explicit logical narrow-aisle group-capacity violations."""

        if self.warehouse_map is None:
            return []
        conflicts: list[Conflict] = []
        aisle_sets = [
            {position_to_tuple(position) for position in aisle}
            for aisle in self.warehouse_map.narrow_aisles
        ]
        for aisle_index, aisle_cells in enumerate(aisle_sets):
            capacity = self._narrow_aisle_capacity(aisle_index)
            samples: list[
                tuple[int, tuple[str, ...], Position]
            ] = []
            for time_step in _time_range(paths):
                occupants = []
                for path in paths:
                    position = _position_at(path, time_step)
                    if position is not None and position_to_tuple(position) in aisle_cells:
                        occupants.append((path.robot_id, position))
                robot_ids = sorted({robot_id for robot_id, _ in occupants})
                if len(robot_ids) > capacity:
                    samples.append(
                        (
                            time_step,
                            tuple(robot_ids),
                            occupants[0][1],
                        )
                    )
            for start_time, end_time, robot_ids, position in (
                _merge_narrow_aisle_samples(samples)
            ):
                conflicts.append(
                    Conflict(
                        conflict_id=(
                            f"narrow_aisle_capacity_{aisle_index}_"
                            f"{start_time}_{end_time}"
                        ),
                        conflict_type="narrow_aisle_capacity",
                        robot_ids=list(robot_ids),
                        time_step=start_time,
                        position=position,
                        description=(
                            f"Narrow aisle group {aisle_index} occupancy "
                            f"{len(robot_ids)} exceeds capacity {capacity} "
                            f"from time {start_time} to {end_time}: "
                            f"{list(robot_ids)}."
                        ),
                    )
                )
        return conflicts

    def detect_charger_zone_conflicts(
        self,
        paths: list[RobotPath],
        chargers: list[Charger] | None = None,
    ) -> list[Conflict]:
        """Detect soft congestion exposure around charger zones.

        Exact charging-position capacity is handled by vertex/resource
        capacity validation.  Nearby robots are an operational warning, not a
        collision.
        """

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
                            conflict_type="charger_zone_congestion",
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

        vertex_and_resources = self.detect_vertex_conflicts(paths, chargers)
        vertex = [
            conflict
            for conflict in vertex_and_resources
            if conflict.conflict_type == "vertex"
        ]
        resource_capacity = [
            conflict
            for conflict in vertex_and_resources
            if conflict.conflict_type == "resource_capacity"
        ]
        edge = self.detect_edge_conflicts(paths)
        narrow = self.detect_narrow_aisle_conflicts(paths)
        charger = self.detect_charger_zone_conflicts(paths, chargers)
        workstation = self.detect_workstation_congestion(paths)
        charger_cells = {
            position_to_tuple(position)
            for position in (
                list(self.warehouse_map.charging_zones)
                if self.warehouse_map is not None
                else []
            )
        }
        charger_cells.update(
            position_to_tuple(charger_item.position)
            for charger_item in chargers or []
        )
        charger_capacity = [
            conflict
            for conflict in resource_capacity
            if conflict.position is not None
            and position_to_tuple(conflict.position) in charger_cells
        ]
        charger_capacity_keys = {
            (conflict.time_step, position_to_tuple(conflict.position))
            for conflict in charger_capacity
            if conflict.position is not None
        }
        charger = [
            risk
            for risk in charger
            if risk.position is None
            or (
                risk.time_step,
                position_to_tuple(risk.position),
            )
            not in charger_capacity_keys
        ]
        resource_capacity_keys = {
            (conflict.time_step, position_to_tuple(conflict.position))
            for conflict in resource_capacity
            if conflict.position is not None
        }
        workstation = [
            risk
            for risk in workstation
            if risk.position is None
            or (
                risk.time_step,
                position_to_tuple(risk.position),
            )
            not in resource_capacity_keys
        ]
        hard_conflicts = vertex + edge + resource_capacity + narrow
        soft_risks = charger + workstation
        hard_severity_score = (
            len(vertex) * 2.0
            + len(edge) * 2.5
            + len(resource_capacity) * 2.0
            + len(narrow) * 2.0
        )
        soft_severity_score = len(charger) * 0.5 + len(workstation) * 0.25
        return {
            "vertex_conflicts": vertex,
            "edge_conflicts": edge,
            "resource_capacity_conflicts": resource_capacity,
            "charger_capacity_conflicts": charger_capacity,
            "narrow_aisle_conflicts": narrow,
            "charger_zone_conflicts": charger,
            "workstation_congestion": workstation,
            "hard_conflicts": hard_conflicts,
            "soft_risks": soft_risks,
            # Compatibility: ``all_conflicts`` now has the strict safety
            # meaning implied by its name.  Soft observations remain available
            # through ``all_observations`` and dedicated fields.
            "all_conflicts": hard_conflicts,
            "all_observations": hard_conflicts + soft_risks,
            "conflict_count": len(hard_conflicts),
            "hard_conflict_count": len(hard_conflicts),
            "soft_risk_count": len(soft_risks),
            "hard_severity_score": round(hard_severity_score, 4),
            "soft_severity_score": round(soft_severity_score, 4),
            "severity_score": round(
                hard_severity_score + soft_severity_score,
                4,
            ),
        }

    def _narrow_aisle_capacity(self, aisle_index: int) -> int:
        if self.warehouse_map is None:
            return 1
        raw = self.warehouse_map.metadata.get(
            "narrow_aisle_capacities",
            {},
        )
        if not isinstance(raw, Mapping):
            return 1
        value = raw.get(
            str(aisle_index),
            raw.get(f"aisle_{aisle_index}", raw.get("default", 1)),
        )
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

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


def _merge_narrow_aisle_samples(
    samples: list[tuple[int, tuple[str, ...], Position]],
) -> list[tuple[int, int, tuple[str, ...], Position]]:
    """Merge adjacent samples for one unchanged robot set into one event."""

    if not samples:
        return []
    merged: list[tuple[int, int, tuple[str, ...], Position]] = []
    start_time = previous_time = samples[0][0]
    robot_ids = samples[0][1]
    position = samples[0][2]
    for time_step, current_robot_ids, current_position in samples[1:]:
        if time_step == previous_time + 1 and current_robot_ids == robot_ids:
            previous_time = time_step
            continue
        merged.append((start_time, previous_time, robot_ids, position))
        start_time = previous_time = time_step
        robot_ids = current_robot_ids
        position = current_position
    merged.append((start_time, previous_time, robot_ids, position))
    return merged


def _position_at(robot_path: RobotPath, time_step: int) -> Position | None:
    if time_step < 0 or not robot_path.path:
        return None
    for step in robot_path.path:
        if step.t == time_step:
            return step.position
    return None
