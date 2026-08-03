"""Deterministic runtime conflict classification for simulation evidence.

The legacy simulator stored one ``runtime_vertex`` record for every frame in
which two or more robots shared a coordinate.  That representation is useful
as a raw occupancy sample, but it is not an event count: it does not understand
shared-resource capacity and it repeats a long-lived condition once per frame.
This module derives execution-quality evidence from robot states without
changing simulation movement or replanning semantics.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from itertools import combinations
from typing import Any

from hmars.core.models import Charger, Position, WarehouseMap
from hmars.core.resource_capacity import capacity_for
from hmars.simulation.schemas import RuntimeRobotState, SimulationFrame


@dataclass(frozen=True)
class RuntimeConflictReport:
    """Run-level, de-duplicated runtime traffic evidence."""

    runtime_collision_events: int
    edge_swap_events: int
    runtime_narrow_aisle_capacity_events: int
    shared_resource_waits: int
    congestion_exposure_samples: int
    proximity_warnings: int
    duplicate_frame_samples_removed: int
    legacy_collision_sample_count: int
    shared_resource_co_location_samples: int
    shared_resource_capacity_overflow_samples: int
    shared_resource_wait_samples: int
    narrow_aisle_capacity_samples: int
    proximity_warning_samples: int
    robot_time_samples: int
    active_robot_time_samples: int
    congestion_exposure_per_robot_time: float
    shared_resource_wait_per_robot_time: float
    proximity_warning_per_robot_time: float
    collision_count: int
    collision_count_deprecated: bool = True
    metric_version: str = "runtime_conflicts_v3"
    plan_ids: list[str] = field(default_factory=list)
    event_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe report payload."""

        return asdict(self)


class RuntimeConflictAnalyzer:
    """Classify frame observations into collisions, waits, and warnings."""

    def __init__(
        self,
        warehouse_map: WarehouseMap | None = None,
        chargers: list[Charger] | None = None,
        *,
        workstation_capacity: int = 2,
        delivery_capacity: int = 2,
        charging_zone_capacity: int = 2,
        charger_capacity: int = 1,
    ):
        """Create an analyzer with deterministic default resource capacities."""

        self.warehouse_map = warehouse_map
        self.chargers = chargers or []
        self.default_capacities = {
            "workstation": max(1, int(workstation_capacity)),
            "delivery": max(1, int(delivery_capacity)),
            "charging_zone": max(1, int(charging_zone_capacity)),
            "charger": max(1, int(charger_capacity)),
        }
        self.resource_cells = self._resource_cells()
        self.narrow_aisle_resources = self._narrow_aisle_resources()
        self.congestion_cells = {
            _position_key(position)
            for position in (warehouse_map.congestion_zones if warehouse_map is not None else [])
        }

    def analyze(self, frames: list[SimulationFrame]) -> RuntimeConflictReport:
        """Build de-duplicated runtime evidence from full-resolution frames."""

        ordered_frames = sorted(frames, key=lambda frame: frame.time_step)
        vertex_samples: list[dict[str, Any]] = []
        edge_samples: list[dict[str, Any]] = []
        narrow_aisle_samples: list[dict[str, Any]] = []
        wait_samples: list[dict[str, Any]] = []
        proximity_samples: list[dict[str, Any]] = []
        legacy_samples: list[dict[str, Any]] = []
        congestion_exposure_samples = 0
        shared_co_location_samples = 0
        shared_overflow_samples = 0
        shared_wait_samples = 0
        robot_time_samples = 0
        active_robot_time_samples = 0

        previous: SimulationFrame | None = None
        for frame in ordered_frames:
            occupancy: dict[tuple[int, int], list[RuntimeRobotState]] = defaultdict(list)
            for robot in frame.robot_states:
                if _is_released_terminal(robot, frame.time_step):
                    continue
                robot_time_samples += 1
                if _is_active(robot):
                    active_robot_time_samples += 1
                occupancy[_position_key(robot.position)].append(robot)
                if _is_active(robot) and _position_key(robot.position) in self.congestion_cells:
                    congestion_exposure_samples += 1

            for location, occupants in occupancy.items():
                resource = self.resource_cells.get(location)
                if resource is not None:
                    if len(occupants) > 1:
                        shared_co_location_samples += 1
                    capacity = int(resource["capacity"])
                    if len(occupants) > capacity:
                        shared_overflow_samples += 1
                        ranked = sorted(
                            occupants,
                            key=lambda robot: (0 if _is_active(robot) else 1, robot.robot_id),
                        )
                        for waiter in ranked[capacity:]:
                            shared_wait_samples += 1
                            wait_samples.append(
                                _sample(
                                    event_type="shared_resource_wait",
                                    robot_ids=(waiter.robot_id,),
                                    location=location,
                                    time_step=frame.time_step,
                                    plan_id=frame.plan_id,
                                    source="derived_capacity",
                                    metadata={
                                        "resource_type": resource["resource_type"],
                                        "capacity": capacity,
                                        "observed_occupancy": len(occupants),
                                    },
                                )
                            )
                    continue

                if len(occupants) > 1:
                    for left, right in combinations(sorted(occupants, key=lambda item: item.robot_id), 2):
                        # Idle terminal dwell is not an endlessly repeated collision.
                        # An active robot entering an occupied non-shareable cell is.
                        if not (_is_active(left) or _is_active(right)):
                            continue
                        vertex_samples.append(
                            _sample(
                                event_type="runtime_vertex_collision",
                                robot_ids=(left.robot_id, right.robot_id),
                                location=location,
                                time_step=frame.time_step,
                                plan_id=frame.plan_id,
                                source="observed",
                            )
                        )

            for aisle in self.narrow_aisle_resources:
                aisle_occupants = sorted(
                    (
                        robot
                        for location, robots in occupancy.items()
                        if location in aisle["cells"]
                        for robot in robots
                    ),
                    key=lambda robot: robot.robot_id,
                )
                unique_occupants = {
                    robot.robot_id: robot
                    for robot in aisle_occupants
                }
                if len(unique_occupants) <= int(aisle["capacity"]):
                    continue
                occupied_positions = sorted(
                    {
                        _position_key(robot.position)
                        for robot in unique_occupants.values()
                    }
                )
                representative = occupied_positions[0]
                narrow_aisle_samples.append(
                    _sample(
                        event_type="runtime_narrow_aisle_capacity",
                        robot_ids=tuple(sorted(unique_occupants)),
                        location=representative,
                        location_key=str(aisle["aisle_id"]),
                        time_step=frame.time_step,
                        plan_id=frame.plan_id,
                        source="observed_logical_capacity",
                        metadata={
                            "aisle_id": aisle["aisle_id"],
                            "aisle_index": aisle["aisle_index"],
                            "capacity": aisle["capacity"],
                            "observed_occupancy": len(unique_occupants),
                            "occupied_positions": [
                                _position_dict(position)
                                for position in occupied_positions
                            ],
                        },
                    )
                )

            active_robots = sorted(
                (robot for robot in frame.robot_states if _is_active(robot)),
                key=lambda robot: robot.robot_id,
            )
            for left, right in combinations(active_robots, 2):
                if _manhattan(left.position, right.position) != 1:
                    continue
                endpoints = sorted([_position_key(left.position), _position_key(right.position)])
                proximity_samples.append(
                    _sample(
                        event_type="proximity_warning",
                        robot_ids=(left.robot_id, right.robot_id),
                        location=endpoints[0],
                        location_key=f"{_format_position(endpoints[0])}<>{_format_position(endpoints[1])}",
                        time_step=frame.time_step,
                        plan_id=frame.plan_id,
                        source="observed",
                        metadata={
                            "other_position": _position_dict(endpoints[1]),
                            "manhattan_distance": 1,
                        },
                    )
                )

            if previous is not None and frame.time_step == previous.time_step + 1:
                edge_samples.extend(self._edge_swap_samples(previous, frame))
            previous = frame

            for conflict in frame.conflicts:
                location = _position_key(conflict.position) if conflict.position is not None else (-1, -1)
                legacy_samples.append(
                    _sample(
                        event_type=str(conflict.conflict_type or "legacy_conflict_sample"),
                        robot_ids=tuple(sorted(conflict.robot_ids)),
                        location=location,
                        time_step=frame.time_step,
                        plan_id=frame.plan_id,
                        source="legacy_frame_sample",
                    )
                )

        vertex_events = _merge_continuous_samples(vertex_samples)
        edge_events = _merge_continuous_samples(edge_samples)
        narrow_aisle_events = _merge_continuous_samples(narrow_aisle_samples)
        wait_events = _merge_continuous_samples(wait_samples)
        proximity_events = _merge_continuous_samples(proximity_samples)
        legacy_intervals = _merge_continuous_samples(legacy_samples)
        duplicate_samples = max(0, len(legacy_samples) - len(legacy_intervals))
        unsafe_event_count = len(vertex_events) + len(edge_events)
        event_details = sorted(
            vertex_events
            + edge_events
            + narrow_aisle_events
            + wait_events
            + proximity_events,
            key=lambda item: (int(item["start_time"]), str(item["event_type"]), str(item["event_id"])),
        )
        return RuntimeConflictReport(
            runtime_collision_events=len(vertex_events),
            edge_swap_events=len(edge_events),
            runtime_narrow_aisle_capacity_events=len(narrow_aisle_events),
            shared_resource_waits=len(wait_events),
            congestion_exposure_samples=congestion_exposure_samples,
            proximity_warnings=len(proximity_events),
            duplicate_frame_samples_removed=duplicate_samples,
            legacy_collision_sample_count=len(legacy_samples),
            shared_resource_co_location_samples=shared_co_location_samples,
            shared_resource_capacity_overflow_samples=shared_overflow_samples,
            shared_resource_wait_samples=shared_wait_samples,
            narrow_aisle_capacity_samples=len(narrow_aisle_samples),
            proximity_warning_samples=len(proximity_samples),
            robot_time_samples=robot_time_samples,
            active_robot_time_samples=active_robot_time_samples,
            congestion_exposure_per_robot_time=_normalized_rate(
                congestion_exposure_samples,
                robot_time_samples,
            ),
            shared_resource_wait_per_robot_time=_normalized_rate(
                shared_wait_samples,
                robot_time_samples,
            ),
            proximity_warning_per_robot_time=_normalized_rate(
                len(proximity_samples),
                robot_time_samples,
            ),
            collision_count=unsafe_event_count,
            plan_ids=sorted({str(frame.plan_id) for frame in ordered_frames if frame.plan_id}),
            event_details=event_details,
        )

    def _edge_swap_samples(
        self,
        previous: SimulationFrame,
        current: SimulationFrame,
    ) -> list[dict[str, Any]]:
        previous_by_robot = {robot.robot_id: robot for robot in previous.robot_states}
        current_by_robot = {robot.robot_id: robot for robot in current.robot_states}
        common_ids = sorted(set(previous_by_robot) & set(current_by_robot))
        samples = []
        for left_id, right_id in combinations(common_ids, 2):
            previous_left = previous_by_robot[left_id]
            previous_right = previous_by_robot[right_id]
            current_left = current_by_robot[left_id]
            current_right = current_by_robot[right_id]
            left_from = _position_key(previous_left.position)
            right_from = _position_key(previous_right.position)
            left_to = _position_key(current_left.position)
            right_to = _position_key(current_right.position)
            # Explicit movement checks prevent zero-length waits from becoming swaps.
            if left_from == left_to or right_from == right_to:
                continue
            if left_from != right_to or right_from != left_to:
                continue
            if not (
                _is_active(previous_left)
                or _is_active(current_left)
                or _is_active(previous_right)
                or _is_active(current_right)
            ):
                continue
            endpoints = sorted([left_from, left_to])
            samples.append(
                _sample(
                    event_type="edge_swap",
                    robot_ids=(left_id, right_id),
                    location=endpoints[0],
                    location_key=f"{_format_position(endpoints[0])}<>{_format_position(endpoints[1])}",
                    time_step=current.time_step,
                    plan_id=current.plan_id,
                    source="observed",
                    metadata={
                        "other_position": _position_dict(endpoints[1]),
                        "previous_time_step": previous.time_step,
                    },
                )
            )
        return samples

    def _resource_cells(self) -> dict[tuple[int, int], dict[str, Any]]:
        cells: dict[tuple[int, int], dict[str, Any]] = {}
        if self.warehouse_map is not None:
            for resource_type, positions in (
                ("workstation", self.warehouse_map.workstations),
                ("delivery", self.warehouse_map.delivery_points),
                ("charging_zone", self.warehouse_map.charging_zones),
            ):
                for position in positions:
                    key = _position_key(position)
                    cells[key] = {
                        "resource_type": resource_type,
                        "capacity": self._capacity(resource_type, key),
                    }
        for charger in self.chargers:
            key = _position_key(charger.position)
            cells[key] = {
                "resource_type": "charger",
                "capacity": self._capacity("charger", key),
            }
        return cells

    def _narrow_aisle_resources(self) -> list[dict[str, Any]]:
        """Return logical aisle groups with explicit, positive capacities."""

        if self.warehouse_map is None:
            return []
        raw_capacities = self.warehouse_map.metadata.get(
            "narrow_aisle_capacities",
            {},
        )
        if not isinstance(raw_capacities, dict):
            raw_capacities = {}
        resources: list[dict[str, Any]] = []
        for index, positions in enumerate(self.warehouse_map.narrow_aisles):
            raw_capacity = raw_capacities.get(
                str(index),
                raw_capacities.get(
                    f"aisle_{index}",
                    raw_capacities.get("default", 1),
                ),
            )
            try:
                capacity = max(1, int(raw_capacity))
            except (TypeError, ValueError):
                capacity = 1
            resources.append(
                {
                    "aisle_id": f"narrow_aisle_{index}",
                    "aisle_index": index,
                    "capacity": capacity,
                    "cells": {
                        _position_key(position)
                        for position in positions
                    },
                }
            )
        return resources

    def _capacity(self, resource_type: str, location: tuple[int, int]) -> int:
        default = self.default_capacities[resource_type]
        metadata = self.warehouse_map.metadata if self.warehouse_map is not None else {}
        return capacity_for(metadata, resource_type, location, default)


def _sample(
    *,
    event_type: str,
    robot_ids: tuple[str, ...],
    location: tuple[int, int],
    time_step: int,
    plan_id: str | None,
    source: str,
    location_key: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "event_type": event_type,
        "robot_ids": tuple(sorted(robot_ids)),
        "location": location,
        "location_key": location_key or _format_position(location),
        "time_step": int(time_step),
        "plan_id": str(plan_id) if plan_id else None,
        "source": source,
        "metadata": dict(metadata or {}),
    }


def _merge_continuous_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        key = (
            sample["event_type"],
            tuple(sample["robot_ids"]),
            sample["location_key"],
            sample.get("plan_id"),
            sample.get("source"),
        )
        grouped[key].append(sample)

    events = []
    for key, values in grouped.items():
        by_time = {int(item["time_step"]): item for item in values}
        times = sorted(by_time)
        if not times:
            continue
        start = previous = times[0]
        for index in range(1, len(times) + 1):
            current = times[index] if index < len(times) else None
            if current is not None and current == previous + 1:
                previous = current
                continue
            interval_samples = [by_time[time_step] for time_step in times if start <= time_step <= previous]
            first = interval_samples[0]
            metadata = dict(first.get("metadata", {}))
            occupancies = [
                int(item.get("metadata", {}).get("observed_occupancy", 0) or 0)
                for item in interval_samples
            ]
            if any(occupancies):
                metadata["max_observed_occupancy"] = max(occupancies)
            identity = {
                "event_type": key[0],
                "robot_ids": list(key[1]),
                "location": key[2],
                "plan_id": key[3],
                "start_time": start,
                "end_time": previous,
            }
            digest = sha256(
                json.dumps(identity, ensure_ascii=True, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            events.append(
                {
                    "event_id": f"{key[0]}_{digest}",
                    "event_type": key[0],
                    "robot_ids": list(key[1]),
                    "location": _position_dict(first["location"]),
                    "start_time": start,
                    "end_time": previous,
                    "duration_steps": previous - start + 1,
                    "sample_count": len(interval_samples),
                    "plan_id": key[3],
                    "source": key[4],
                    "metadata": metadata,
                }
            )
            if current is not None:
                start = previous = current
    return events


def _is_active(robot: RuntimeRobotState) -> bool:
    status = str(robot.status).lower()
    return status.endswith("busy") or bool(robot.current_task_id)


def _is_released_terminal(robot: RuntimeRobotState, time_step: int) -> bool:
    """Return whether evidence explicitly proves physical map departure."""

    metadata = robot.metadata if isinstance(robot.metadata, dict) else {}
    return bool(
        metadata.get("occupancy_released") is True
        and metadata.get("lifecycle_state")
        in {"off_map", "parked_outside_shared_space"}
    )


def _normalized_rate(numerator: int, denominator: int) -> float:
    return round(float(numerator) / max(int(denominator), 1), 6)


def _position_key(position: Position) -> tuple[int, int]:
    return int(position.x), int(position.y)


def _position_dict(position: tuple[int, int]) -> dict[str, int]:
    return {"x": int(position[0]), "y": int(position[1])}


def _format_position(position: tuple[int, int]) -> str:
    return f"{int(position[0])},{int(position[1])}"


def _manhattan(left: Position, right: Position) -> int:
    return abs(int(left.x) - int(right.x)) + abs(int(left.y) - int(right.y))
