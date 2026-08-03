"""Time-space reservation table for MAPF planning."""

from __future__ import annotations

from copy import deepcopy

from hmars.core.models import Position, RobotPath, WarehouseMap
from hmars.utils.geometry import position_to_tuple


class ReservationTable:
    """Store vertex, edge, and CBS-style constraints."""

    def __init__(self):
        """Create an empty reservation table."""

        self.vertex_reservations: dict[tuple[int, int, int], set[str]] = {}
        self.edge_reservations: dict[tuple[tuple[int, int], tuple[int, int], int], set[str]] = {}
        self.vertex_capacities: dict[tuple[int, int], int] = {}
        self.group_reservations: dict[tuple[str, int], set[str]] = {}
        self.group_capacities: dict[str, int] = {}
        self.position_groups: dict[tuple[int, int], set[str]] = {}
        self.vertex_constraints: dict[str, set[tuple[int, int, int]]] = {}
        self.edge_constraints: dict[str, set[tuple[tuple[int, int], tuple[int, int], int]]] = {}

    def reserve_path(self, robot_path: RobotPath) -> None:
        """Reserve all vertices and edges in a RobotPath."""

        previous: Position | None = None
        for step in robot_path.path:
            key = (*position_to_tuple(step.position), step.t)
            self.vertex_reservations.setdefault(key, set()).add(robot_path.robot_id)
            self._reserve_position_groups(
                robot_path.robot_id,
                step.position,
                step.t,
            )
            if previous is not None:
                edge_key = (position_to_tuple(previous), position_to_tuple(step.position), step.t)
                self.edge_reservations.setdefault(edge_key, set()).add(robot_path.robot_id)
            previous = step.position

    def reserve_continuation(
        self,
        *,
        robot_id: str,
        origin: Position,
        origin_time: int,
        continuation: RobotPath,
    ) -> None:
        """Reserve a typed suffix whose shared origin lives in another path.

        A :class:`TerminalEgressPlan` starts at ``task_end + 1`` and therefore
        must not duplicate the task-delivery sample in its own path.  This
        helper preserves the otherwise invisible first movement edge from the
        delivery cell to the first egress sample and validates the one-tick
        hand-off before mutating the reservation table.
        """

        if continuation.robot_id != robot_id:
            raise ValueError(
                "Continuation robot does not match reservation owner: "
                f"{continuation.robot_id!r} != {robot_id!r}."
            )
        previous_position = deepcopy(origin)
        previous_time = int(origin_time)
        for step in continuation.path:
            if int(step.t) != previous_time + 1:
                raise ValueError(
                    "Continuation must advance exactly one time step: "
                    f"expected {previous_time + 1}, observed {step.t}."
                )
            distance = (
                abs(int(step.position.x) - int(previous_position.x))
                + abs(int(step.position.y) - int(previous_position.y))
            )
            if distance > 1:
                raise ValueError(
                    "Continuation contains a non-adjacent transition: "
                    f"distance={distance} at t={step.t}."
                )
            self.reserve_vertex(robot_id, step.position, int(step.t))
            self.reserve_edge(
                robot_id,
                previous_position,
                step.position,
                int(step.t),
            )
            previous_position = step.position
            previous_time = int(step.t)

    @classmethod
    def build_from_paths(cls, paths: list[RobotPath]) -> "ReservationTable":
        """Build a reservation table from a list of paths."""

        table = cls()
        for path in paths:
            table.reserve_path(path)
        return table

    def is_vertex_reserved(
        self,
        position: Position,
        time_step: int,
        ignore_robot_id: str | None = None,
    ) -> bool:
        """Return whether a vertex is reserved at a time step."""

        position_key = position_to_tuple(position)
        robots = self.vertex_reservations.get((*position_key, time_step), set())
        occupied_by_others = {robot_id for robot_id in robots if robot_id != ignore_robot_id}
        capacity = self.vertex_capacities.get(position_key, 1)
        if len(occupied_by_others) >= capacity:
            return True
        for group_id in self.position_groups.get(position_key, set()):
            group_robots = self.group_reservations.get(
                (group_id, int(time_step)),
                set(),
            )
            group_others = {
                robot_id
                for robot_id in group_robots
                if robot_id != ignore_robot_id
            }
            if len(group_others) >= self.group_capacities.get(group_id, 1):
                return True
        return False

    def set_vertex_capacity(self, position: Position, capacity: int) -> None:
        """Set an explicit shared-resource capacity for one map cell."""

        self.vertex_capacities[position_to_tuple(position)] = max(1, int(capacity))

    def reserve_vertex(self, robot_id: str, position: Position, time_step: int) -> None:
        """Reserve one vertex without constructing a synthetic RobotPath."""

        key = (*position_to_tuple(position), int(time_step))
        self.vertex_reservations.setdefault(key, set()).add(robot_id)
        self._reserve_position_groups(robot_id, position, int(time_step))

    def reserve_stationary_interval(
        self,
        robot_id: str,
        position: Position,
        start_time: int,
        end_time: int,
    ) -> None:
        """Reserve an inclusive finite interval for a stationary robot.

        Initial parking and inter-task idle time are physical occupancy, even
        though they are not task-path edges.  Keeping this helper finite is
        deliberate: callers must choose an auditable planning horizon rather
        than creating an unbounded terminal reservation.
        """

        start = max(0, int(start_time))
        end = int(end_time)
        if end < start:
            return
        for time_step in range(start, end + 1):
            self.reserve_vertex(robot_id, position, time_step)

    def release_stationary_interval(
        self,
        robot_id: str,
        position: Position,
        start_time: int,
        end_time: int,
    ) -> int:
        """Release one robot's stationary interval and synchronized groups.

        The method intentionally touches no movement edge: a stationary hold
        never creates one.  Empty buckets are removed so occupancy diagnostics
        and cloned tables cannot retain ghost reservations.
        """

        start = max(0, int(start_time))
        end = int(end_time)
        if end < start:
            return 0
        released = 0
        x, y = position_to_tuple(position)
        group_ids = self.position_groups.get((x, y), set())
        for time_step in range(start, end + 1):
            vertex_key = (x, y, time_step)
            robots = self.vertex_reservations.get(vertex_key)
            if robots is not None and robot_id in robots:
                robots.discard(robot_id)
                released += 1
                if not robots:
                    self.vertex_reservations.pop(vertex_key, None)
            for group_id in group_ids:
                group_key = (group_id, time_step)
                group_robots = self.group_reservations.get(group_key)
                if group_robots is None:
                    continue
                group_robots.discard(robot_id)
                if not group_robots:
                    self.group_reservations.pop(group_key, None)
        return released

    def release_robot_future(
        self,
        robot_id: str,
        start_time: int,
    ) -> dict[str, int]:
        """Remove all reservations for ``robot_id`` at/after ``start_time``.

        Runtime replanning occasionally replaces a complete future suffix,
        not just a stationary hold.  This fail-closed helper keeps vertex,
        logical-group, and edge calendars synchronized for that operation.
        """

        floor = max(0, int(start_time))
        removed = {"vertices": 0, "groups": 0, "edges": 0}
        for key, robots in list(self.vertex_reservations.items()):
            if key[2] < floor or robot_id not in robots:
                continue
            robots.discard(robot_id)
            removed["vertices"] += 1
            if not robots:
                self.vertex_reservations.pop(key, None)
        for key, robots in list(self.group_reservations.items()):
            if key[1] < floor or robot_id not in robots:
                continue
            robots.discard(robot_id)
            removed["groups"] += 1
            if not robots:
                self.group_reservations.pop(key, None)
        for key, robots in list(self.edge_reservations.items()):
            if key[2] < floor or robot_id not in robots:
                continue
            robots.discard(robot_id)
            removed["edges"] += 1
            if not robots:
                self.edge_reservations.pop(key, None)
        return removed

    def configure_group_capacity(
        self,
        group_id: str,
        positions: list[Position],
        capacity: int = 1,
    ) -> None:
        """Configure a capacity shared by every cell in one logical group.

        Narrow aisles are logical resources: occupying different cells of the
        same single-lane aisle at the same time still consumes the same group
        capacity.  Existing vertex reservations are projected into the group
        so cloned or pre-populated tables remain safe.
        """

        normalized_id = str(group_id)
        self.group_capacities[normalized_id] = max(1, int(capacity))
        cells = {position_to_tuple(position) for position in positions}
        for cell in cells:
            self.position_groups.setdefault(cell, set()).add(normalized_id)
        for (x, y, time_step), robot_ids in self.vertex_reservations.items():
            if (x, y) in cells:
                self.group_reservations.setdefault(
                    (normalized_id, time_step),
                    set(),
                ).update(robot_ids)

    def configure_narrow_aisles(self, warehouse_map: WarehouseMap) -> None:
        """Apply the map's explicit single-lane aisle-group capacities."""

        raw_capacities = warehouse_map.metadata.get(
            "narrow_aisle_capacities",
            {},
        )
        if not isinstance(raw_capacities, dict):
            raw_capacities = {}
        for index, aisle in enumerate(warehouse_map.narrow_aisles):
            capacity = raw_capacities.get(
                str(index),
                raw_capacities.get(
                    f"aisle_{index}",
                    raw_capacities.get("default", 1),
                ),
            )
            self.configure_group_capacity(
                f"narrow_aisle_{index}",
                list(aisle),
                int(capacity),
            )

    def _reserve_position_groups(
        self,
        robot_id: str,
        position: Position,
        time_step: int,
    ) -> None:
        for group_id in self.position_groups.get(
            position_to_tuple(position),
            set(),
        ):
            self.group_reservations.setdefault(
                (group_id, int(time_step)),
                set(),
            ).add(robot_id)

    def reserve_edge(
        self,
        robot_id: str,
        from_pos: Position,
        to_pos: Position,
        time_step: int,
    ) -> None:
        """Reserve one directed movement edge."""

        key = (position_to_tuple(from_pos), position_to_tuple(to_pos), int(time_step))
        self.edge_reservations.setdefault(key, set()).add(robot_id)

    def is_edge_reserved(
        self,
        from_pos: Position,
        to_pos: Position,
        time_step: int,
        ignore_robot_id: str | None = None,
    ) -> bool:
        """Return whether an edge swap or traversal is reserved."""

        forward = (position_to_tuple(from_pos), position_to_tuple(to_pos), time_step)
        reverse = (position_to_tuple(to_pos), position_to_tuple(from_pos), time_step)
        robots = self.edge_reservations.get(forward, set()) | self.edge_reservations.get(reverse, set())
        return any(robot_id != ignore_robot_id for robot_id in robots)

    def add_vertex_constraint(self, robot_id: str, position: Position, time_step: int) -> None:
        """Add a robot-specific vertex constraint."""

        self.vertex_constraints.setdefault(robot_id, set()).add((*position_to_tuple(position), time_step))

    def add_edge_constraint(
        self,
        robot_id: str,
        from_pos: Position,
        to_pos: Position,
        time_step: int,
    ) -> None:
        """Add a robot-specific edge constraint."""

        self.edge_constraints.setdefault(robot_id, set()).add(
            (position_to_tuple(from_pos), position_to_tuple(to_pos), time_step)
        )

    def is_constrained(
        self,
        robot_id: str,
        position: Position,
        time_step: int,
        prev_position: Position | None = None,
    ) -> bool:
        """Return whether the robot is blocked by explicit constraints."""

        vertex_key = (*position_to_tuple(position), time_step)
        if vertex_key in self.vertex_constraints.get(robot_id, set()):
            return True
        if prev_position is not None:
            edge_key = (position_to_tuple(prev_position), position_to_tuple(position), time_step)
            if edge_key in self.edge_constraints.get(robot_id, set()):
                return True
        return False

    def clone(self) -> "ReservationTable":
        """Return a deep copy for CBS branch expansion."""

        cloned = ReservationTable()
        cloned.vertex_reservations = deepcopy(self.vertex_reservations)
        cloned.edge_reservations = deepcopy(self.edge_reservations)
        cloned.vertex_capacities = deepcopy(self.vertex_capacities)
        cloned.group_reservations = deepcopy(self.group_reservations)
        cloned.group_capacities = deepcopy(self.group_capacities)
        cloned.position_groups = deepcopy(self.position_groups)
        cloned.vertex_constraints = deepcopy(self.vertex_constraints)
        cloned.edge_constraints = deepcopy(self.edge_constraints)
        return cloned

    def get_occupancy_at(self, time_step: int) -> dict[tuple[int, int], list[str]]:
        """Return vertex occupancy at one time step."""

        occupancy: dict[tuple[int, int], list[str]] = {}
        for (x, y, t), robot_ids in self.vertex_reservations.items():
            if t == time_step:
                occupancy[(x, y)] = sorted(robot_ids)
        return occupancy

    def get_robot_position(self, robot_id: str, time_step: int) -> Position | None:
        """Return a robot position at a time step if reserved."""

        for (x, y, t), robot_ids in self.vertex_reservations.items():
            if t == time_step and robot_id in robot_ids:
                return Position(x=x, y=y)
        return None

    def get_position_robots(self, position: Position, time_step: int) -> list[str]:
        """Return robots occupying a position at a time step."""

        return sorted(self.vertex_reservations.get((*position_to_tuple(position), time_step), set()))

    def get_edge_occupancy(self, time_step: int) -> dict[tuple[tuple[int, int], tuple[int, int]], list[str]]:
        """Return edge occupancy at one time step."""

        occupancy: dict[tuple[tuple[int, int], tuple[int, int]], list[str]] = {}
        for (from_pos, to_pos, t), robot_ids in self.edge_reservations.items():
            if t == time_step:
                occupancy[(from_pos, to_pos)] = sorted(robot_ids)
        return occupancy

    def get_hotspots(self, top_k: int = 10) -> list[dict[str, object]]:
        """Return the most frequently occupied positions."""

        counts: dict[tuple[int, int], set[tuple[str, int]]] = {}
        for (x, y, t), robot_ids in self.vertex_reservations.items():
            bucket = counts.setdefault((x, y), set())
            for robot_id in robot_ids:
                bucket.add((robot_id, t))
        ranked = sorted(counts.items(), key=lambda item: (-len(item[1]), item[0]))
        return [
            {"position": {"x": position[0], "y": position[1]}, "occupancy_count": len(entries)}
            for position, entries in ranked[:top_k]
        ]

    def clear(self) -> None:
        """Remove all reservations and constraints."""

        self.vertex_reservations.clear()
        self.edge_reservations.clear()
        self.vertex_capacities.clear()
        self.group_reservations.clear()
        self.group_capacities.clear()
        self.position_groups.clear()
        self.vertex_constraints.clear()
        self.edge_constraints.clear()
