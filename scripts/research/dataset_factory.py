"""Deterministic synthetic warehouse datasets for formal H-MARS experiments.

The generated inputs are controlled synthetic scenarios.  They are not
measurements from a physical warehouse and must never be described as such in
papers or reports.  The factory separates a topology hash from a dataset hash:
the former identifies warehouse geometry, while the latter also includes load
profile, scale, seed, robots, orders, inventory, rules, and event regime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


GENERATOR_VERSION = "1.4"
TERMINAL_PARKING_SEMANTICS_VERSION = 1
TERMINAL_PARKING_POLICY = "fixed_home_bay"
# Fixed topology-level capacity covering the largest registered standard
# scale.  Requests above this capacity fail closed instead of inventing bays.
TERMINAL_PARKING_BAY_COUNT = 16
SYNTHETIC_DATA_ORIGIN = "controlled_synthetic_experiment_input"
SYNTHETIC_DISCLOSURE = (
    "本数据集由 H-MARS 研究数据集工厂按固定拓扑、负载剖面与随机种子合成，"
    "不是对真实仓库的现场测量。"
)

TOPOLOGY_IDS = (
    "sparse_wide",
    "parallel_standard",
    "dense_narrow",
    "multi_resource",
    "asymmetric_bottleneck",
)
PROFILE_IDS = (
    "balanced",
    "deadline_pressure",
    "energy_pressure",
    "congestion_pressure",
    "mixed_risk",
)
EVENT_REGIMES = ("none", "standard_dynamic", "high_disruption")

REQUIRED_ARTIFACTS = (
    "map.json",
    "warehouse.json",
    "orders.csv",
    "robots.csv",
    "robots.json",
    "shelves.csv",
    "chargers.csv",
    "items.csv",
    "events.json",
    "rules.md",
)

PositionTuple = tuple[int, int]


class DatasetFactoryError(RuntimeError):
    """Base error raised by the research dataset factory."""


class DatasetValidationError(DatasetFactoryError):
    """Raised when a generated or supplied scenario fails validation."""

    def __init__(self, report: "DatasetValidationReport"):
        super().__init__("Research dataset validation failed: " + "; ".join(report.errors))
        self.report = report


@dataclass(frozen=True)
class ScenarioScale:
    """Robot and order counts for one controlled experiment scale."""

    name: str
    robot_count: int
    order_count: int

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Scale name must not be blank")
        if self.robot_count <= 0 or self.order_count <= 0:
            raise ValueError("robot_count and order_count must be positive")
        if self.order_count < self.robot_count:
            raise ValueError("order_count must be at least robot_count")


DEFAULT_SCALES: dict[str, ScenarioScale] = {
    "small": ScenarioScale("small", robot_count=8, order_count=40),
    "medium": ScenarioScale("medium", robot_count=12, order_count=60),
    "large": ScenarioScale("large", robot_count=16, order_count=80),
}


@dataclass(frozen=True)
class ScenarioRequest:
    """Complete deterministic input specification for one generated dataset."""

    topology_id: str
    profile_id: str
    scale: ScenarioScale
    seed: int
    event_regime: str = "none"

    def __post_init__(self) -> None:
        if self.topology_id not in TOPOLOGY_IDS:
            raise ValueError(f"Unknown topology_id {self.topology_id!r}")
        if self.profile_id not in PROFILE_IDS:
            raise ValueError(f"Unknown profile_id {self.profile_id!r}")
        if self.event_regime not in EVENT_REGIMES:
            raise ValueError(f"Unknown event_regime {self.event_regime!r}")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def scenario_id(self) -> str:
        """Return a stable, filesystem-safe scenario identifier."""

        return (
            f"{self.topology_id}__{self.profile_id}__{self.scale.name}"
            f"__r{self.scale.robot_count}_o{self.scale.order_count}"
            f"__s{self.seed:04d}__{self.event_regime}"
        )


@dataclass(frozen=True)
class GeneratedScenario:
    """Paths and hashes returned after one scenario is generated and checked."""

    scenario_id: str
    dataset_dir: Path
    layout_id: str
    layout_hash: str
    dataset_hash: str
    scenario_definition_path: Path
    validation: "DatasetValidationReport"

    def campaign_case(self) -> dict[str, Any]:
        """Return a case record directly accepted by ``ResearchCampaign``."""

        definition = _read_json(self.scenario_definition_path)
        request = definition["request"]
        return {
            "case_id": self.scenario_id,
            "parameters": {
                "topology_id": request["topology_id"],
                "profile_id": request["profile_id"],
                "scale": request["scale"],
                "robot_count": request["robot_count"],
                "order_count": request["order_count"],
                "seed": request["seed"],
                "event_regime": request["event_regime"],
                "layout_id": self.layout_id,
                "layout_hash": self.layout_hash,
                "dataset_hash": self.dataset_hash,
                "terminal_semantics_version": definition.get(
                    "terminal_semantics_version"
                ),
                "terminal_parking_policy": definition.get(
                    "terminal_parking_policy"
                ),
            },
            "metadata": {
                "dataset_path": str(self.dataset_dir.resolve()),
                "data_origin": SYNTHETIC_DATA_ORIGIN,
            },
        }


@dataclass(frozen=True)
class DatasetValidationReport:
    """Deterministic validation outcome and audit metrics."""

    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""

        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class _TopologyTemplate:
    layout_id: str
    name: str
    width: int
    height: int
    rack_cells: frozenset[PositionTuple]
    barrier_cells: frozenset[PositionTuple]
    narrow_aisles: tuple[tuple[PositionTuple, ...], ...]
    workstations: tuple[PositionTuple, ...]
    delivery_points: tuple[PositionTuple, ...]
    charging_zones: tuple[PositionTuple, ...]
    congestion_zones: tuple[PositionTuple, ...]
    spawn_regions: tuple[tuple[int, int, int, int], ...]
    functional_zones: Mapping[str, Mapping[str, list[int]]]
    workstation_capacity: int = 2
    delivery_capacity: int = 2
    charging_capacity: int = 1
    bottleneck_cells: tuple[PositionTuple, ...] = ()

    @property
    def obstacles(self) -> frozenset[PositionTuple]:
        return self.rack_cells | self.barrier_cells


def _rect(x1: int, y1: int, x2: int, y2: int) -> set[PositionTuple]:
    return {(x, y) for x in range(x1, x2 + 1) for y in range(y1, y2 + 1)}


def _vertical(x: int, y1: int, y2: int, *, gaps: Iterable[int] = ()) -> set[PositionTuple]:
    gap_set = set(gaps)
    return {(x, y) for y in range(y1, y2 + 1) if y not in gap_set}


def _build_topology(topology_id: str) -> _TopologyTemplate:
    """Build one of five independently specified warehouse topologies."""

    if topology_id == "sparse_wide":
        racks = set()
        for y1, y2 in ((5, 7), (11, 13), (16, 18)):
            for x1, x2 in ((5, 12), (17, 24), (29, 37)):
                racks |= _rect(x1, y1, x2, y2)
        return _TopologyTemplate(
            layout_id="layout_sparse_wide_v1",
            name="Sparse wide-aisle fulfillment layout",
            width=44,
            height=26,
            rack_cells=frozenset(racks),
            barrier_cells=frozenset(),
            narrow_aisles=(
                tuple((x, 9) for x in range(3, 41)),
                tuple((x, 20) for x in range(3, 41)),
            ),
            workstations=((7, 22), (21, 22), (35, 22)),
            delivery_points=((12, 24), (28, 24), (40, 24)),
            charging_zones=((2, 1), (15, 1), (29, 1), (42, 1)),
            congestion_zones=tuple((x, 20) for x in range(18, 25)),
            spawn_regions=((1, 1, 42, 3),),
            functional_zones={
                "storage": {"x_range": [3, 40], "y_range": [4, 19]},
                "workstation": {"x_range": [3, 40], "y_range": [21, 22]},
                "delivery": {"x_range": [3, 42], "y_range": [23, 25]},
                "charging": {"x_range": [1, 42], "y_range": [0, 3]},
            },
            bottleneck_cells=tuple((x, 20) for x in range(18, 25)),
        )

    if topology_id == "parallel_standard":
        racks = set()
        for x1, x2 in ((4, 6), (10, 12), (16, 18), (22, 24), (28, 29)):
            racks |= _rect(x1, 5, x2, 20)
        return _TopologyTemplate(
            layout_id="layout_parallel_standard_v1",
            name="Parallel rack standard layout",
            width=32,
            height=30,
            rack_cells=frozenset(racks),
            barrier_cells=frozenset(),
            narrow_aisles=tuple(
                tuple((x, y) for y in range(4, 22)) for x in (2, 8, 14, 20, 26, 31)
            ),
            workstations=((5, 24), (12, 24), (20, 24), (27, 24)),
            delivery_points=((7, 28), (16, 28), (25, 28)),
            charging_zones=((2, 1), (11, 1), (21, 1), (30, 1)),
            congestion_zones=tuple((x, 22) for x in range(10, 23)),
            spawn_regions=((1, 1, 30, 3),),
            functional_zones={
                "storage": {"x_range": [2, 30], "y_range": [4, 21]},
                "cross_aisle": {"x_range": [1, 31], "y_range": [22, 23]},
                "workstation": {"x_range": [3, 29], "y_range": [24, 25]},
                "delivery": {"x_range": [3, 29], "y_range": [27, 29]},
                "charging": {"x_range": [1, 30], "y_range": [0, 2]},
            },
            bottleneck_cells=tuple((x, 22) for x in range(13, 20)),
        )

    if topology_id == "dense_narrow":
        racks = set()
        for x1, x2 in ((4, 5), (8, 9), (12, 13), (16, 17), (20, 21), (24, 25)):
            racks |= _rect(x1, 5, x2, 14)
            racks |= _rect(x1, 17, x2, 27)
        return _TopologyTemplate(
            layout_id="layout_dense_narrow_v1",
            name="Dense narrow-aisle storage layout",
            width=29,
            height=36,
            rack_cells=frozenset(racks),
            barrier_cells=frozenset(),
            narrow_aisles=tuple(
                tuple((x, y) for y in range(4, 29)) for x in (2, 7, 11, 15, 19, 23, 27)
            ),
            workstations=((4, 30), (10, 30), (18, 30), (25, 30)),
            delivery_points=((6, 34), (14, 34), (22, 34)),
            charging_zones=((1, 1), (9, 1), (19, 1), (27, 1)),
            congestion_zones=tuple((x, 15) for x in range(6, 24)),
            spawn_regions=((1, 1, 27, 3),),
            functional_zones={
                "storage": {"x_range": [2, 27], "y_range": [4, 28]},
                "cross_aisle": {"x_range": [1, 27], "y_range": [15, 16]},
                "workstation": {"x_range": [2, 27], "y_range": [29, 31]},
                "delivery": {"x_range": [2, 27], "y_range": [33, 35]},
                "charging": {"x_range": [0, 28], "y_range": [0, 3]},
            },
            bottleneck_cells=tuple((x, 15) for x in range(10, 20)),
        )

    if topology_id == "multi_resource":
        racks = set()
        for bounds in (
            (5, 5, 11, 11),
            (16, 5, 22, 11),
            (5, 16, 11, 22),
            (16, 16, 22, 22),
            (27, 8, 31, 18),
        ):
            racks |= _rect(*bounds)
        return _TopologyTemplate(
            layout_id="layout_multi_resource_v1",
            name="Distributed multi-resource warehouse layout",
            width=42,
            height=32,
            rack_cells=frozenset(racks),
            barrier_cells=frozenset(),
            narrow_aisles=(
                tuple((14, y) for y in range(3, 26)),
                tuple((25, y) for y in range(3, 26)),
                tuple((x, 14) for x in range(3, 27)),
                tuple((x, 14) for x in range(32, 38)),
            ),
            workstations=((34, 5), (34, 11), (34, 18), (34, 24), (14, 27)),
            delivery_points=((40, 7), (40, 15), (40, 23), (25, 29)),
            charging_zones=((2, 2), (12, 2), (24, 2), (38, 2), (2, 28), (38, 28)),
            congestion_zones=((14, 14), (25, 14), (32, 14), (33, 14), (34, 14)),
            spawn_regions=((1, 1, 40, 3), (1, 26, 40, 30)),
            functional_zones={
                "storage": {"x_range": [3, 32], "y_range": [4, 23]},
                "distributed_workstation": {"x_range": [13, 35], "y_range": [4, 28]},
                "delivery": {"x_range": [24, 41], "y_range": [5, 30]},
                "charging": {"x_range": [0, 41], "y_range": [0, 30]},
            },
            workstation_capacity=3,
            delivery_capacity=3,
            bottleneck_cells=((14, 14), (25, 14), (32, 14)),
        )

    if topology_id == "asymmetric_bottleneck":
        racks = set()
        for bounds in (
            (4, 5, 10, 11),
            (4, 16, 10, 23),
            (13, 5, 17, 12),
            (23, 4, 29, 10),
            (25, 16, 33, 23),
        ):
            racks |= _rect(*bounds)
        barrier = _vertical(20, 2, 27, gaps=(8, 9, 20))
        return _TopologyTemplate(
            layout_id="layout_asymmetric_bottleneck_v1",
            name="Asymmetric dual-gateway bottleneck layout",
            width=38,
            height=30,
            rack_cells=frozenset(racks),
            barrier_cells=frozenset(barrier),
            narrow_aisles=(
                tuple((x, 9) for x in range(2, 4)),
                tuple((x, 9) for x in range(11, 13)),
                tuple((x, 9) for x in range(18, 23)),
                tuple((x, 9) for x in range(30, 37)),
                tuple((x, 20) for x in range(2, 4)),
                tuple((x, 20) for x in range(11, 25)),
                tuple((x, 20) for x in range(34, 37)),
            ),
            workstations=((3, 26), (15, 26), (27, 26), (35, 26)),
            delivery_points=((24, 28), (31, 28), (36, 28)),
            charging_zones=((2, 1), (12, 1), (27, 1), (36, 1)),
            congestion_zones=((19, 8), (20, 8), (21, 8), (19, 9), (20, 9), (21, 9)),
            spawn_regions=((1, 1, 18, 3), (22, 1, 36, 3)),
            functional_zones={
                "west_storage": {"x_range": [2, 18], "y_range": [4, 24]},
                "east_storage": {"x_range": [22, 35], "y_range": [3, 24]},
                "gateway": {"x_range": [19, 21], "y_range": [8, 20]},
                "workstation": {"x_range": [2, 36], "y_range": [25, 27]},
                "delivery": {"x_range": [22, 37], "y_range": [27, 29]},
                "charging": {"x_range": [1, 37], "y_range": [0, 2]},
            },
            bottleneck_cells=((20, 8), (20, 9), (20, 20)),
        )

    raise ValueError(f"Unknown topology_id {topology_id!r}")


def _position(value: PositionTuple) -> dict[str, int]:
    return {"x": value[0], "y": value[1]}


def _position_key(value: PositionTuple) -> str:
    return f"{value[0]},{value[1]}"


def _sorted_positions(values: Iterable[PositionTuple]) -> list[dict[str, int]]:
    return [_position(value) for value in sorted(set(values), key=lambda item: (item[1], item[0]))]


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _hash_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rng(seed: int, namespace: str) -> random.Random:
    material = f"hmars:{GENERATOR_VERSION}:{seed}:{namespace}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16], "big"))


def _map_payload(
    template: _TopologyTemplate,
    parking_bays: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    capacities = {
        "workstations": {
            _position_key(point): template.workstation_capacity for point in template.workstations
        },
        "delivery_points": {
            _position_key(point): template.delivery_capacity for point in template.delivery_points
        },
        "charging_zones": {
            _position_key(point): template.charging_capacity for point in template.charging_zones
        },
        "chargers": {
            _position_key(point): template.charging_capacity for point in template.charging_zones
        },
        "parking_bays": {
            _position_key(
                (
                    int(bay["position"]["x"]),
                    int(bay["position"]["y"]),
                )
            ): int(bay["capacity"])
            for bay in parking_bays
        },
    }
    payload = {
        "width": template.width,
        "height": template.height,
        "obstacles": _sorted_positions(template.obstacles),
        "narrow_aisles": [
            [_position(point) for point in aisle] for aisle in template.narrow_aisles
        ],
        "workstations": [_position(point) for point in template.workstations],
        "delivery_points": [_position(point) for point in template.delivery_points],
        "charging_zones": [_position(point) for point in template.charging_zones],
        "congestion_zones": [_position(point) for point in template.congestion_zones],
        "metadata": {
            "layout_id": template.layout_id,
            "layout_name": template.name,
            "coordinate_system": "integer_grid",
            "generator_version": GENERATOR_VERSION,
            "data_origin": SYNTHETIC_DATA_ORIGIN,
            "synthetic": True,
            "physical_measurement": False,
            "functional_zones": dict(template.functional_zones),
            # ``resource_capacities`` is the canonical runtime field.
            # ``facility_capacities`` remains as a backwards-compatible alias
            # for datasets generated before the runtime schema was unified.
            "resource_capacities": capacities,
            "facility_capacities": capacities,
            # Each declared narrow aisle is a logical single-lane resource,
            # matching the generated rule that only one robot may occupy an
            # aisle group at one time.  An explicit schema avoids relying on a
            # detector-only assumption.
            "narrow_aisle_capacities": {
                str(index): 1
                for index, _ in enumerate(template.narrow_aisles)
            },
            "terminal_parking": {
                "semantics_version": TERMINAL_PARKING_SEMANTICS_VERSION,
                "policy": TERMINAL_PARKING_POLICY,
                "home_assignment_rule": "robot_initial_position_matches_parking_bay",
                "terminal_occupancy": (
                    "physical_hold_until_next_departure_or_validation_horizon"
                ),
                "bays": [dict(bay) for bay in parking_bays],
            },
            "bottleneck_cells": [_position(point) for point in template.bottleneck_cells],
        },
    }
    payload["metadata"]["layout_hash"] = _compute_layout_hash(payload)
    return payload


def _compute_layout_hash(map_payload: Mapping[str, Any]) -> str:
    canonical = json.loads(json.dumps(map_payload, ensure_ascii=False))
    canonical.get("metadata", {}).pop("layout_hash", None)
    return _hash_json(canonical)


def _inside(point: PositionTuple, width: int, height: int) -> bool:
    return 0 <= point[0] < width and 0 <= point[1] < height


def _neighbors(point: PositionTuple, width: int, height: int) -> Iterable[PositionTuple]:
    x, y = point
    for candidate in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
        if _inside(candidate, width, height):
            yield candidate


def _free_cells(template: _TopologyTemplate) -> set[PositionTuple]:
    return {
        (x, y)
        for x in range(template.width)
        for y in range(template.height)
        if (x, y) not in template.obstacles
    }


def _reachable(
    start: PositionTuple,
    free: set[PositionTuple],
    width: int,
    height: int,
) -> set[PositionTuple]:
    if start not in free:
        return set()
    visited = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for candidate in _neighbors(current, width, height):
            if candidate in free and candidate not in visited:
                visited.add(candidate)
                queue.append(candidate)
    return visited


def _shortest_path_length(
    start: PositionTuple,
    goal: PositionTuple,
    free: set[PositionTuple],
    width: int,
    height: int,
) -> int:
    if start == goal:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        current, distance = queue.popleft()
        for candidate in _neighbors(current, width, height):
            if candidate not in free or candidate in visited:
                continue
            if candidate == goal:
                return distance + 1
            visited.add(candidate)
            queue.append((candidate, distance + 1))
    raise DatasetFactoryError(f"No path between {start} and {goal}")


def _farthest_points(
    candidates: Sequence[PositionTuple],
    count: int,
    rng: random.Random,
) -> list[PositionTuple]:
    if count > len(candidates):
        raise DatasetFactoryError(f"Need {count} positions but only {len(candidates)} are available")
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    selected = [shuffled[0]]
    remaining = set(shuffled[1:])
    while len(selected) < count:
        best_distance = -1
        best_candidates: list[PositionTuple] = []
        for point in remaining:
            distance = min(
                abs(point[0] - chosen[0]) + abs(point[1] - chosen[1])
                for chosen in selected
            )
            if distance > best_distance:
                best_distance = distance
                best_candidates = [point]
            elif distance == best_distance:
                best_candidates.append(point)
        best_candidates.sort()
        chosen = best_candidates[rng.randrange(len(best_candidates))]
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _derive_shelf_points(template: _TopologyTemplate) -> list[PositionTuple]:
    free = _free_cells(template)
    facilities = (
        set(template.workstations) | set(template.delivery_points) | set(template.charging_zones)
    )
    candidates: set[PositionTuple] = set()
    for rack_cell in template.rack_cells:
        for neighbor in _neighbors(rack_cell, template.width, template.height):
            if neighbor in free and neighbor not in facilities:
                candidates.add(neighbor)
    if len(candidates) < 12:
        raise DatasetFactoryError(f"Topology {template.layout_id} has too few shelf access points")
    return sorted(candidates, key=lambda item: (item[1], item[0]))


def _terminal_parking_bays(
    template: _TopologyTemplate,
) -> list[dict[str, Any]]:
    """Return fixed, topology-level home bays outside shared work areas.

    The bay set is independent of scenario seed, profile, and scale so it is
    part of the warehouse layout hash rather than a treatment-dependent load
    variable.  Robot instances later select distinct bays from this fixed set.
    """

    free = _free_cells(template)
    narrow_cells = {
        point for aisle in template.narrow_aisles for point in aisle
    }
    excluded = (
        set(_derive_shelf_points(template))
        | set(template.workstations)
        | set(template.delivery_points)
        | set(template.charging_zones)
        | set(template.congestion_zones)
        | narrow_cells
    )
    candidates: set[PositionTuple] = set()
    for x1, y1, x2, y2 in template.spawn_regions:
        for x in range(x1, x2 + 1):
            for y in range(y1, y2 + 1):
                point = (x, y)
                if point in free and point not in excluded:
                    candidates.add(point)
    if len(candidates) < TERMINAL_PARKING_BAY_COUNT:
        raise DatasetFactoryError(
            f"Topology {template.layout_id} has only {len(candidates)} safe "
            f"terminal parking candidates; {TERMINAL_PARKING_BAY_COUNT} are required"
        )
    selected = _farthest_points(
        sorted(candidates),
        TERMINAL_PARKING_BAY_COUNT,
        _rng(0, f"terminal-parking:{template.layout_id}"),
    )
    selected.sort(key=lambda item: (item[1], item[0]))
    return [
        {
            "parking_id": f"parking_{index:03d}",
            "position": _position(point),
            "capacity": 1,
        }
        for index, point in enumerate(selected, start=1)
    ]


def _spawn_positions(
    template: _TopologyTemplate,
    count: int,
    excluded: set[PositionTuple],
    seed: int,
) -> list[PositionTuple]:
    free = _free_cells(template)
    candidates: list[PositionTuple] = []
    for x1, y1, x2, y2 in template.spawn_regions:
        for x in range(x1, x2 + 1):
            for y in range(y1, y2 + 1):
                point = (x, y)
                if point in free and point not in excluded:
                    candidates.append(point)
    return _farthest_points(sorted(set(candidates)), count, _rng(seed, "robot-spawns"))


def _robot_rows(
    request: ScenarioRequest,
    template: _TopologyTemplate,
    shelf_points: Sequence[PositionTuple],
    parking_bays: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    del shelf_points  # Bay legality was established at topology construction.
    if request.scale.robot_count > len(parking_bays):
        raise DatasetFactoryError(
            f"Scale {request.scale.name} requests {request.scale.robot_count} robots "
            f"but topology {template.layout_id} declares only {len(parking_bays)} "
            "fixed home parking bays"
        )
    bays_by_point = {
        (
            int(bay["position"]["x"]),
            int(bay["position"]["y"]),
        ): bay
        for bay in parking_bays
    }
    spawns = _farthest_points(
        sorted(bays_by_point),
        request.scale.robot_count,
        _rng(request.seed, "robot-home-parking-bindings"),
    )
    randomizer = _rng(request.seed, f"robots:{request.profile_id}")
    csv_rows: list[dict[str, Any]] = []
    json_rows: list[dict[str, Any]] = []
    for index, point in enumerate(spawns, start=1):
        if request.profile_id == "energy_pressure":
            battery = randomizer.randint(28, 58)
        elif request.profile_id == "mixed_risk":
            battery = randomizer.randint(35, 88)
        elif request.profile_id == "deadline_pressure":
            battery = randomizer.randint(62, 94)
        else:
            battery = randomizer.randint(68, 98)
        max_payload = (14, 18, 22, 24)[(index - 1) % 4]
        speed = (0.9, 1.0, 1.1, 1.0)[(index - 1) % 4]
        robot_id = f"robot_{index:03d}"
        home_parking_id = str(bays_by_point[point]["parking_id"])
        csv_rows.append(
            {
                "robot_id": robot_id,
                "x": point[0],
                "y": point[1],
                "battery": battery,
                "max_payload": max_payload,
                "current_load": 0,
                "status": "idle",
                "assigned_task_id": "",
                "speed": speed,
                "home_parking_id": home_parking_id,
            }
        )
        json_rows.append(
            {
                "robot_id": robot_id,
                "initial_position": _position(point),
                "battery": battery,
                "max_payload": max_payload,
                "status": "idle",
                "speed": speed,
                "home_parking_id": home_parking_id,
            }
        )
    return csv_rows, json_rows


def _selected_shelf_points(
    template: _TopologyTemplate,
    order_count: int,
) -> list[PositionTuple]:
    candidates = _derive_shelf_points(template)
    target_count = min(len(candidates), max(20, min(48, (order_count + 1) // 2)))
    return _farthest_points(
        candidates,
        target_count,
        _rng(0, f"shelf-access:{template.layout_id}:{target_count}"),
    )


def _select_order_locations(
    request: ScenarioRequest,
    template: _TopologyTemplate,
    shelf_points: Sequence[PositionTuple],
    order_index: int,
    randomizer: random.Random,
) -> tuple[int, PositionTuple]:
    if request.profile_id == "congestion_pressure":
        hotspot = template.bottleneck_cells[0] if template.bottleneck_cells else template.congestion_zones[0]
        ranked = sorted(
            range(len(shelf_points)),
            key=lambda index: (
                abs(shelf_points[index][0] - hotspot[0])
                + abs(shelf_points[index][1] - hotspot[1]),
                index,
            ),
        )
        shelf_index = randomizer.choice(ranked[: max(4, len(ranked) // 3)])
        delivery = min(
            template.workstations,
            key=lambda point: abs(point[0] - hotspot[0]) + abs(point[1] - hotspot[1]),
        )
        return shelf_index, delivery

    if request.profile_id == "energy_pressure":
        ranked = sorted(
            range(len(shelf_points)),
            key=lambda index: min(
                abs(shelf_points[index][0] - charger[0])
                + abs(shelf_points[index][1] - charger[1])
                for charger in template.charging_zones
            ),
            reverse=True,
        )
        shelf_index = randomizer.choice(ranked[: max(5, len(ranked) // 2)])
        delivery = max(
            template.workstations,
            key=lambda point: abs(point[0] - shelf_points[shelf_index][0])
            + abs(point[1] - shelf_points[shelf_index][1]),
        )
        return shelf_index, delivery

    if request.profile_id == "mixed_risk" and order_index % 3 == 0:
        hotspot = template.bottleneck_cells[-1] if template.bottleneck_cells else template.congestion_zones[-1]
        shelf_index = min(
            range(len(shelf_points)),
            key=lambda index: abs(shelf_points[index][0] - hotspot[0])
            + abs(shelf_points[index][1] - hotspot[1]),
        )
        delivery = template.workstations[order_index % min(2, len(template.workstations))]
        return shelf_index, delivery

    return (
        randomizer.randrange(len(shelf_points)),
        template.workstations[randomizer.randrange(len(template.workstations))],
    )


def _profile_order_attributes(
    request: ScenarioRequest,
    order_index: int,
    created_time: int,
    estimated_steps: int,
    randomizer: random.Random,
) -> tuple[int, int, float, str, bool]:
    profile = request.profile_id
    if profile == "deadline_pressure":
        priority = randomizer.randint(7, 10)
        slack = randomizer.randint(6, 20) + max(2, int(estimated_steps * 0.12))
    elif profile == "energy_pressure":
        priority = randomizer.randint(3, 8)
        slack = randomizer.randint(65, 125)
    elif profile == "congestion_pressure":
        priority = randomizer.randint(4, 9)
        slack = randomizer.randint(25, 65)
    elif profile == "mixed_risk":
        priority = randomizer.randint(5, 10)
        slack = (
            randomizer.randint(8, 25)
            if order_index % 3 == 0
            else randomizer.randint(35, 90)
        )
    else:
        priority = randomizer.randint(3, 8)
        slack = randomizer.randint(55, 120)

    weight = round(randomizer.uniform(0.4, 12.0), 2)
    fragile = randomizer.random() < (0.28 if profile == "mixed_risk" else 0.18)
    if weight >= 9.5:
        order_type = "heavy"
    elif priority >= 9:
        order_type = "urgent"
    elif fragile:
        order_type = "fragile"
    else:
        order_type = "normal"
    deadline = created_time + estimated_steps + slack
    return priority, deadline, weight, order_type, fragile


def _inventory_and_orders(
    request: ScenarioRequest,
    template: _TopologyTemplate,
    shelf_points: Sequence[PositionTuple],
    robots: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    free = _free_cells(template)
    robot_points = [(int(row["x"]), int(row["y"])) for row in robots]
    randomizer = _rng(request.seed, f"orders:{request.profile_id}")
    shelf_items: list[list[str]] = [[] for _ in shelf_points]
    item_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []

    for index in range(1, request.scale.order_count + 1):
        shelf_index, delivery = _select_order_locations(
            request,
            template,
            shelf_points,
            index - 1,
            randomizer,
        )
        pickup = shelf_points[shelf_index]
        robot_to_pickup = min(
            _shortest_path_length(
                point,
                pickup,
                free,
                template.width,
                template.height,
            )
            for point in robot_points
        )
        pickup_to_delivery = _shortest_path_length(
            pickup,
            delivery,
            free,
            template.width,
            template.height,
        )
        created_time = ((index - 1) * 3) % max(12, request.scale.order_count // 2)
        priority, deadline, weight, order_type, fragile = _profile_order_attributes(
            request,
            index - 1,
            created_time,
            robot_to_pickup + pickup_to_delivery,
            randomizer,
        )
        item_id = f"item_{index:04d}"
        shelf_items[shelf_index].append(item_id)
        item_rows.append(
            {
                "item_id": item_id,
                "name": f"Synthetic SKU {index:04d}",
                "category": ("electronics", "mechanical", "packing", "safety")[index % 4],
                "weight": weight,
                "fragile": str(fragile).lower(),
            }
        )
        order_rows.append(
            {
                "order_id": f"order_{index:04d}",
                "item_id": item_id,
                "shelf_id": f"shelf_{shelf_index + 1:03d}",
                "pickup_x": pickup[0],
                "pickup_y": pickup[1],
                "delivery_x": delivery[0],
                "delivery_y": delivery[1],
                "priority": priority,
                "deadline": deadline,
                "weight": weight,
                "order_type": order_type,
                "created_time": created_time,
            }
        )

    shelf_rows = [
        {
            "shelf_id": f"shelf_{index + 1:03d}",
            "x": point[0],
            "y": point[1],
            "item_ids": ";".join(shelf_items[index]),
        }
        for index, point in enumerate(shelf_points)
    ]
    return shelf_rows, item_rows, order_rows


def _charger_rows(template: _TopologyTemplate) -> list[dict[str, Any]]:
    return [
        {
            "charger_id": f"charger_{index:03d}",
            "x": point[0],
            "y": point[1],
            "status": "available",
            "occupied_by": "",
            "charging_rate": 1.5 if index in (1, len(template.charging_zones)) else 1.3,
        }
        for index, point in enumerate(template.charging_zones, start=1)
    ]


def _events_payload(
    request: ScenarioRequest,
    template: _TopologyTemplate,
    robots: Sequence[Mapping[str, Any]],
    orders: Sequence[Mapping[str, Any]],
    chargers: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    schedule = _event_schedule_registration(request, template)
    if request.event_regime == "none":
        events: list[dict[str, Any]] = []
        blocked_registration: dict[str, Any] | None = None
    else:
        blocked, blocked_registration = _registered_blocked_aisle_target(
            request,
            template,
        )
        battery_index = _rng(
            request.seed,
            "event-target:battery-drop",
        ).randrange(len(robots))
        events = [
            {
                "event_id": "event_001",
                "event_type": "aisle_blocked",
                "trigger_time": schedule["trigger_times"]["event_001"],
                "target_id": f"aisle_cell_{blocked[0]}_{blocked[1]}",
                "description": "Controlled synthetic aisle obstruction.",
                "payload": {
                    "blocked_cells": [_position(blocked)],
                    "registration": blocked_registration,
                },
            },
            {
                "event_id": "event_002",
                "event_type": "battery_drop",
                "trigger_time": schedule["trigger_times"]["event_002"],
                "target_id": str(robots[battery_index]["robot_id"]),
                "description": "Controlled synthetic battery telemetry deviation.",
                "payload": {
                    "battery_delta": -12,
                    "registration": {
                        "selection_algorithm": "seeded_uniform_choice_v1",
                        "selection_seed": request.seed,
                        "selection_namespace": "event-target:battery-drop",
                        "candidate_count": len(robots),
                        "selected_index": battery_index,
                    },
                },
            },
        ]
        if request.event_regime == "high_disruption":
            charger_index = _rng(
                request.seed,
                "event-target:charger-occupied",
            ).randrange(len(chargers))
            fault_candidates = [
                index for index in range(len(robots)) if index != battery_index
            ] or [battery_index]
            fault_choice_index = _rng(
                request.seed,
                "event-target:robot-fault",
            ).randrange(len(fault_candidates))
            fault_index = fault_candidates[fault_choice_index]
            urgent_index = _rng(
                request.seed,
                "event-target:urgent-workstation-order",
            ).randrange(len(orders))
            urgent_source = orders[urgent_index]
            events.extend(
                [
                    {
                        "event_id": "event_003",
                        "event_type": "charger_occupied",
                        "trigger_time": schedule["trigger_times"]["event_003"],
                        "target_id": str(chargers[charger_index]["charger_id"]),
                        "description": "Controlled synthetic charger occupancy.",
                        "payload": {
                            "duration": max(
                                8,
                                int(schedule["workload_horizon_proxy"] * 0.18),
                            ),
                            "registration": {
                                "selection_algorithm": "seeded_uniform_choice_v1",
                                "selection_seed": request.seed,
                                "selection_namespace": "event-target:charger-occupied",
                                "candidate_count": len(chargers),
                                "selected_index": charger_index,
                            },
                        },
                    },
                    {
                        "event_id": "event_004",
                        "event_type": "robot_fault",
                        "trigger_time": schedule["trigger_times"]["event_004"],
                        "target_id": str(robots[fault_index]["robot_id"]),
                        "description": "Controlled synthetic robot fault.",
                        "payload": {
                            "fault_code": "SYNTHETIC_DRIVE_FAULT",
                            "registration": {
                                "selection_algorithm": "seeded_uniform_choice_v1_excluding_battery_target",
                                "selection_seed": request.seed,
                                "selection_namespace": "event-target:robot-fault",
                                "candidate_count": len(fault_candidates),
                                "selected_index": fault_choice_index,
                            },
                        },
                    },
                    {
                        "event_id": "event_005",
                        "event_type": "urgent_order_inserted",
                        "trigger_time": schedule["trigger_times"]["event_005"],
                        "target_id": "urgent_order_synthetic_001",
                        "description": "Controlled synthetic urgent shelf-to-workstation order.",
                        "payload": {
                            "event_subtype": "workstation_handoff",
                            "item_id": str(urgent_source["item_id"]),
                            "shelf_id": str(urgent_source["shelf_id"]),
                            "pickup_location": {
                                "x": int(urgent_source["pickup_x"]),
                                "y": int(urgent_source["pickup_y"]),
                            },
                            "workstation_location": {
                                "x": int(urgent_source["delivery_x"]),
                                "y": int(urgent_source["delivery_y"]),
                            },
                            "priority": 10,
                            "deadline_window": max(
                                20,
                                int(schedule["workload_horizon_proxy"] * 0.30),
                            ),
                            "registration": {
                                "selection_algorithm": "seeded_uniform_choice_v1",
                                "selection_seed": request.seed,
                                "selection_namespace": "event-target:urgent-workstation-order",
                                "candidate_count": len(orders),
                                "selected_index": urgent_index,
                                "task_semantics": "shelf_pickup_to_workstation_handoff",
                            },
                        },
                    },
                ]
            )
        events.sort(key=lambda item: (int(item["trigger_time"]), str(item["event_id"])))
    scheduled_events = [
        {
            "event_id": str(event["event_id"]),
            "event_type": str(event["event_type"]),
            "trigger_time": int(event["trigger_time"]),
            "target_id": event.get("target_id"),
        }
        for event in events
    ]
    registration = {
        **schedule,
        "scheduled_events": scheduled_events,
        "scheduled_events_hash": _hash_json(scheduled_events),
        "blocked_aisle_selection": blocked_registration,
        "selection_boundary": (
            "All event times and targets are derived only from the scenario request, "
            "topology, entities, and seed before planning. No plan or simulation result "
            "is inspected when selecting an event."
        ),
    }
    return {
        "events": events,
        "event_regime": request.event_regime,
        "event_registration": registration,
        "data_origin": SYNTHETIC_DATA_ORIGIN,
        "synthetic": True,
    }


def _event_schedule_registration(
    request: ScenarioRequest,
    template: _TopologyTemplate,
) -> dict[str, Any]:
    """Pre-register event times from workload inputs, never from plan outcomes."""

    workload_batches = max(
        1,
        math.ceil(request.scale.order_count / request.scale.robot_count),
    )
    scale_pressure_batches = max(
        0,
        math.ceil(request.scale.order_count / 40) - 1,
    )
    effective_workload_batches = workload_batches + scale_pressure_batches
    nominal_route_steps = max(8, (template.width + template.height) // 3)
    workload_horizon_proxy = max(
        48,
        effective_workload_batches * nominal_route_steps,
    )
    fractions = {
        "event_001": 0.28,
        "event_005": 0.40,
        "event_002": 0.52,
        "event_003": 0.68,
        "event_004": 0.82,
    }
    trigger_times: dict[str, int] = {}
    last_time = 0
    for event_id in ("event_001", "event_005", "event_002", "event_003", "event_004"):
        trigger_time = max(last_time + 1, int(round(workload_horizon_proxy * fractions[event_id])))
        trigger_times[event_id] = trigger_time
        last_time = trigger_time
    return {
        "schedule_policy": "workload_proxy_fraction_v1",
        "workload_horizon_proxy": workload_horizon_proxy,
        "workload_batches": workload_batches,
        "scale_pressure_batches": scale_pressure_batches,
        "effective_workload_batches": effective_workload_batches,
        "nominal_route_steps": nominal_route_steps,
        "trigger_fractions": fractions,
        "trigger_times": trigger_times,
        "simulation_horizon_contract": (
            "SimulationService extends its horizon through the latest registered "
            "trigger and does not early-stop while registered events remain pending."
        ),
    }


def _registered_blocked_aisle_target(
    request: ScenarioRequest,
    template: _TopologyTemplate,
) -> tuple[PositionTuple, dict[str, Any]]:
    """Select one aisle cell from a topology-only, pre-registered candidate set."""

    free = _free_cells(template)
    if template.bottleneck_cells:
        candidate_source = "topology.bottleneck_cells"
        raw_candidates = template.bottleneck_cells
    else:
        candidate_source = "topology.narrow_aisles"
        raw_candidates = tuple(
            point
            for aisle in template.narrow_aisles
            for point in aisle
        )
    candidates = sorted(
        {
            point
            for point in raw_candidates
            if point in free
        }
    )
    if not candidates:
        raise DatasetFactoryError(
            f"Topology {template.layout_id} has no free pre-registered aisle event candidates"
        )
    namespace = f"event-target:blocked-aisle:{template.layout_id}"
    selected_index = _rng(request.seed, namespace).randrange(len(candidates))
    selected = candidates[selected_index]
    candidate_payload = [_position(point) for point in candidates]
    registration = {
        "candidate_source": candidate_source,
        "candidate_cells": candidate_payload,
        "candidate_cells_hash": _hash_json(candidate_payload),
        "candidate_count": len(candidates),
        "selection_algorithm": "seeded_uniform_choice_v1",
        "selection_seed": request.seed,
        "selection_namespace": namespace,
        "selected_index": selected_index,
        "selected_cell": _position(selected),
    }
    return selected, registration


def _rules_text() -> str:
    return """# H-MARS 合成实验场景规则

> 数据声明：本规则集服务于受控合成实验，不代表任何具体企业仓库制度。

- 电量低于 30% 的机器人不得承担预计长距离任务。
- 故障或离线机器人不得参与任务分配。
- 订单重量不得超过被分配机器人的最大载荷。
- 易碎品任务应优先采用低拥堵路径。
- 紧急订单优先级高于普通订单。
- 同一窄通道同一时刻只允许一台机器人占用。
- 充电资源不足时，低电量机器人优先。
- 共享工作站、交付点与充电位不得超过各自容量。
- 发生机器人故障、通道阻塞或电量异常下降时应触发重规划评估。
"""


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate_research_dataset(
    output_dir: str | Path,
    request: ScenarioRequest,
) -> GeneratedScenario:
    """Generate, hash, and strictly validate one immutable scenario directory."""

    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Dataset directory must be empty: {target}")
    target.mkdir(parents=True, exist_ok=True)

    template = _build_topology(request.topology_id)
    parking_bays = _terminal_parking_bays(template)
    map_payload = _map_payload(template, parking_bays)
    layout_hash = str(map_payload["metadata"]["layout_hash"])
    shelf_points = _selected_shelf_points(template, request.scale.order_count)
    robot_rows, robot_json_rows = _robot_rows(
        request,
        template,
        shelf_points,
        parking_bays,
    )
    shelf_rows, item_rows, order_rows = _inventory_and_orders(
        request,
        template,
        shelf_points,
        robot_rows,
    )
    charger_rows = _charger_rows(template)
    events_payload = _events_payload(
        request,
        template,
        robot_rows,
        order_rows,
        charger_rows,
    )

    warehouse_payload = {
        "warehouse_id": request.scenario_id,
        "layout_file": "map.json",
        "dimensions": {
            "width": template.width,
            "height": template.height,
            "unit": "grid_cell",
        },
        "zones": [
            {"zone_id": key, "name": key.replace("_", " ").title(), **value}
            for key, value in template.functional_zones.items()
        ],
        "process_flow": [
            "storage_shelf_pickup",
            "amr_transport",
            "workstation_processing",
            "delivery_handoff",
        ],
        "active_runtime_sources": {
            "robots": "robots.csv",
            "orders": "orders.csv",
            "shelves": "shelves.csv",
            "chargers": "chargers.csv",
            "events": "events.json",
            "rules": "rules.md",
        },
        "semantic_mirrors": {"robots": "robots.json"},
        "metadata": {
            "scenario_id": request.scenario_id,
            "layout_id": template.layout_id,
            "layout_hash": layout_hash,
            "data_origin": SYNTHETIC_DATA_ORIGIN,
            "synthetic": True,
            "physical_measurement": False,
            "terminal_parking": {
                "semantics_version": TERMINAL_PARKING_SEMANTICS_VERSION,
                "policy": TERMINAL_PARKING_POLICY,
                "declared_bay_count": len(parking_bays),
            },
        },
    }

    _write_json(target / "map.json", map_payload)
    _write_json(target / "warehouse.json", warehouse_payload)
    _write_csv(
        target / "orders.csv",
        (
            "order_id",
            "item_id",
            "shelf_id",
            "pickup_x",
            "pickup_y",
            "delivery_x",
            "delivery_y",
            "priority",
            "deadline",
            "weight",
            "order_type",
            "created_time",
        ),
        order_rows,
    )
    _write_csv(
        target / "robots.csv",
        (
            "robot_id",
            "x",
            "y",
            "battery",
            "max_payload",
            "current_load",
            "status",
            "assigned_task_id",
            "speed",
            "home_parking_id",
        ),
        robot_rows,
    )
    _write_json(target / "robots.json", {"robots": robot_json_rows})
    _write_csv(target / "shelves.csv", ("shelf_id", "x", "y", "item_ids"), shelf_rows)
    _write_csv(
        target / "chargers.csv",
        ("charger_id", "x", "y", "status", "occupied_by", "charging_rate"),
        charger_rows,
    )
    _write_csv(
        target / "items.csv",
        ("item_id", "name", "category", "weight", "fragile"),
        item_rows,
    )
    _write_json(target / "events.json", events_payload)
    (target / "rules.md").write_text(_rules_text(), encoding="utf-8")

    artifact_hashes = {name: _hash_file(target / name) for name in REQUIRED_ARTIFACTS}
    request_payload = {
        "topology_id": request.topology_id,
        "profile_id": request.profile_id,
        "scale": request.scale.name,
        "robot_count": request.scale.robot_count,
        "order_count": request.scale.order_count,
        "seed": request.seed,
        "event_regime": request.event_regime,
    }
    dataset_hash = _hash_json(
        {
            "generator_version": GENERATOR_VERSION,
            "request": request_payload,
            "artifact_hashes": artifact_hashes,
        }
    )
    definition = {
        "schema_version": "1.0",
        "generator_version": GENERATOR_VERSION,
        "scenario_id": request.scenario_id,
        "data_origin": SYNTHETIC_DATA_ORIGIN,
        "synthetic": True,
        "physical_measurement": False,
        "terminal_semantics_version": TERMINAL_PARKING_SEMANTICS_VERSION,
        "terminal_parking_policy": TERMINAL_PARKING_POLICY,
        "disclosure": SYNTHETIC_DISCLOSURE,
        "request": request_payload,
        "layout": {
            "layout_id": template.layout_id,
            "layout_hash": layout_hash,
            "width": template.width,
            "height": template.height,
        },
        "counts": {
            "robots": len(robot_rows),
            "orders": len(order_rows),
            "shelves": len(shelf_rows),
            "chargers": len(charger_rows),
            "items": len(item_rows),
            "events": len(events_payload["events"]),
            "parking_bays": len(parking_bays),
        },
        "event_registration": events_payload["event_registration"],
        "artifact_hashes": artifact_hashes,
        "dataset_hash": dataset_hash,
        "validation": {"status": "pending"},
    }
    definition_path = target / "scenario_definition.json"
    _write_json(definition_path, definition)

    report = validate_research_dataset(target, strict=False)
    definition["validation"] = {
        "status": "passed" if report.valid else "failed",
        **report.to_dict(),
    }
    _write_json(definition_path, definition)
    if not report.valid:
        raise DatasetValidationError(report)
    return GeneratedScenario(
        scenario_id=request.scenario_id,
        dataset_dir=target,
        layout_id=template.layout_id,
        layout_hash=layout_hash,
        dataset_hash=dataset_hash,
        scenario_definition_path=definition_path,
        validation=report,
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DatasetFactoryError(f"JSON root must be an object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _points(values: Sequence[Mapping[str, Any]]) -> list[PositionTuple]:
    return [(int(value["x"]), int(value["y"])) for value in values]


def _validate_registered_events(
    events_payload: Mapping[str, Any],
    definition: Mapping[str, Any],
    *,
    map_payload: Mapping[str, Any],
    free: set[PositionTuple],
    robots: Sequence[Mapping[str, Any]],
    orders: Sequence[Mapping[str, Any]],
    shelves: Sequence[Mapping[str, Any]],
    chargers: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    facility_groups: Mapping[str, set[PositionTuple]],
) -> tuple[list[str], dict[str, Any]]:
    """Validate event schedule/targets without consulting an executed plan."""

    errors: list[str] = []
    raw_events = events_payload.get("events")
    if not isinstance(raw_events, list):
        return ["events_not_a_list"], {"scheduled_event_count": 0}
    registration = events_payload.get("event_registration")
    if not isinstance(registration, dict):
        return ["missing_event_registration"], {
            "scheduled_event_count": len(raw_events)
        }
    if definition.get("event_registration") != registration:
        errors.append("event_registration_definition_mismatch")
    if registration.get("schedule_policy") != "workload_proxy_fraction_v1":
        errors.append("invalid_event_schedule_policy")
    if "No plan or simulation result" not in str(
        registration.get("selection_boundary", "")
    ):
        errors.append("missing_event_selection_boundary")

    scheduled = [
        {
            "event_id": str(event.get("event_id", "")),
            "event_type": str(event.get("event_type", "")),
            "trigger_time": int(event.get("trigger_time", -1)),
            "target_id": event.get("target_id"),
        }
        for event in raw_events
        if isinstance(event, dict)
    ]
    if registration.get("scheduled_events") != scheduled:
        errors.append("scheduled_event_registration_mismatch")
    if registration.get("scheduled_events_hash") != _hash_json(scheduled):
        errors.append("scheduled_event_hash_mismatch")
    if len(scheduled) != len(raw_events):
        errors.append("invalid_event_record")
    ids = [item["event_id"] for item in scheduled]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_event_ids")
    if any(item["trigger_time"] <= 0 for item in scheduled):
        errors.append("invalid_event_trigger_time")
    if scheduled != sorted(
        scheduled,
        key=lambda item: (item["trigger_time"], item["event_id"]),
    ):
        errors.append("events_not_sorted_by_registered_trigger")
    horizon_proxy = int(registration.get("workload_horizon_proxy", 0) or 0)
    if scheduled and horizon_proxy < max(item["trigger_time"] for item in scheduled):
        errors.append("event_after_registered_horizon_proxy")

    request = definition.get("request", {})
    expected_regime = str(request.get("event_regime", ""))
    if events_payload.get("event_regime") != expected_regime:
        errors.append("event_regime_mismatch")
    if expected_regime == "none" and raw_events:
        errors.append("events_present_in_none_regime")
    if expected_regime != "none" and not raw_events:
        errors.append("dynamic_regime_has_no_events")

    robot_ids = {str(row.get("robot_id", "")) for row in robots}
    charger_ids = {str(row.get("charger_id", "")) for row in chargers}
    item_ids = {str(row.get("item_id", "")) for row in items}
    shelf_by_id = {str(row.get("shelf_id", "")): row for row in shelves}
    order_by_item = {
        str(row.get("item_id", "")): row
        for row in orders
    }
    blocked_candidate_count = 0
    urgent_subtypes: list[str] = []
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        event_id = str(event.get("event_id", ""))
        event_type = str(event.get("event_type", ""))
        target_id = str(event.get("target_id", ""))
        payload = event.get("payload", {})
        if not isinstance(payload, dict):
            errors.append(f"invalid_event_payload:{event_id}")
            continue
        event_registration = payload.get("registration", {})
        if not isinstance(event_registration, dict):
            errors.append(f"missing_target_registration:{event_id}")
            event_registration = {}
        if event_registration.get("selection_seed") != request.get("seed"):
            errors.append(f"event_selection_seed_mismatch:{event_id}")

        if event_type == "aisle_blocked":
            blocked_cells = _points(payload.get("blocked_cells", []))
            candidate_cells = _points(
                event_registration.get("candidate_cells", [])
            )
            blocked_candidate_count = len(candidate_cells)
            source = event_registration.get("candidate_source")
            if source == "topology.bottleneck_cells":
                expected_candidates = {
                    point
                    for point in _points(
                        map_payload.get("metadata", {}).get(
                            "bottleneck_cells",
                            [],
                        )
                    )
                    if point in free
                }
            elif source == "topology.narrow_aisles":
                expected_candidates = {
                    point
                    for aisle in map_payload.get("narrow_aisles", [])
                    for point in _points(aisle)
                    if point in free
                }
            else:
                expected_candidates = set()
                errors.append(f"invalid_blocked_candidate_source:{event_id}")
            if set(candidate_cells) != expected_candidates:
                errors.append(f"blocked_candidate_set_mismatch:{event_id}")
            if event_registration.get("candidate_cells_hash") != _hash_json(
                [_position(point) for point in candidate_cells]
            ):
                errors.append(f"blocked_candidate_hash_mismatch:{event_id}")
            selected = event_registration.get("selected_cell")
            selected_point = (
                (int(selected["x"]), int(selected["y"]))
                if isinstance(selected, dict)
                and "x" in selected
                and "y" in selected
                else None
            )
            selected_index = event_registration.get("selected_index")
            if (
                not isinstance(selected_index, int)
                or selected_index < 0
                or selected_index >= len(candidate_cells)
                or selected_point != candidate_cells[selected_index]
            ):
                errors.append(f"invalid_blocked_selection_index:{event_id}")
            if (
                len(blocked_cells) != 1
                or blocked_cells[0] != selected_point
                or selected_point not in free
            ):
                errors.append(f"invalid_blocked_event_target:{event_id}")
            elif target_id != (
                f"aisle_cell_{selected_point[0]}_{selected_point[1]}"
            ):
                errors.append(f"invalid_blocked_event_target:{event_id}")
        elif event_type in {"battery_drop", "robot_fault"}:
            if target_id not in robot_ids:
                errors.append(f"event_target_robot_missing:{event_id}:{target_id}")
        elif event_type == "charger_occupied":
            if target_id not in charger_ids:
                errors.append(f"event_target_charger_missing:{event_id}:{target_id}")
        elif event_type == "urgent_order_inserted":
            subtype = str(payload.get("event_subtype", ""))
            urgent_subtypes.append(subtype)
            item_id = str(payload.get("item_id", ""))
            shelf_id = str(payload.get("shelf_id", ""))
            shelf = shelf_by_id.get(shelf_id)
            pickup = payload.get("pickup_location")
            pickup_point = (
                (int(pickup["x"]), int(pickup["y"]))
                if isinstance(pickup, dict)
                and "x" in pickup
                and "y" in pickup
                else None
            )
            shelf_point = (
                (int(shelf["x"]), int(shelf["y"]))
                if shelf is not None
                else None
            )
            if item_id not in item_ids or item_id not in order_by_item:
                errors.append(f"urgent_event_item_missing:{event_id}:{item_id}")
            if (
                shelf is None
                or item_id
                not in {
                    part
                    for part in str(shelf.get("item_ids", "")).split(";")
                    if part
                }
                or pickup_point != shelf_point
            ):
                errors.append(f"urgent_event_pickup_invalid:{event_id}")
            if subtype == "workstation_handoff":
                target = payload.get("workstation_location")
                target_point = (
                    (int(target["x"]), int(target["y"]))
                    if isinstance(target, dict)
                    and "x" in target
                    and "y" in target
                    else None
                )
                if target_point not in facility_groups["workstations"]:
                    errors.append(f"urgent_event_workstation_invalid:{event_id}")
                if (
                    event_registration.get("task_semantics")
                    != "shelf_pickup_to_workstation_handoff"
                ):
                    errors.append(f"urgent_event_semantics_mismatch:{event_id}")
            elif subtype == "direct_delivery":
                target = payload.get("delivery_location")
                target_point = (
                    (int(target["x"]), int(target["y"]))
                    if isinstance(target, dict)
                    and "x" in target
                    and "y" in target
                    else None
                )
                if target_point not in facility_groups["delivery_points"]:
                    errors.append(f"urgent_direct_delivery_target_invalid:{event_id}")
                if (
                    event_registration.get("task_semantics")
                    != "explicit_direct_delivery"
                ):
                    errors.append(f"urgent_direct_delivery_semantics_mismatch:{event_id}")
            else:
                errors.append(f"urgent_event_subtype_missing:{event_id}")
        else:
            errors.append(f"unsupported_registered_event_type:{event_id}:{event_type}")

    return errors, {
        "scheduled_event_count": len(scheduled),
        "registered_event_horizon_proxy": horizon_proxy,
        "latest_registered_event_time": max(
            (item["trigger_time"] for item in scheduled),
            default=0,
        ),
        "blocked_aisle_candidate_count": blocked_candidate_count,
        "urgent_event_subtypes": sorted(set(urgent_subtypes)),
        "event_schedule_policy": registration.get("schedule_policy"),
    }


def validate_research_dataset(
    dataset_dir: str | Path,
    *,
    strict: bool = True,
) -> DatasetValidationReport:
    """Validate topology, capacities, entities, reachability, and hashes."""

    root = Path(dataset_dir)
    errors: list[str] = []
    warnings: list[str] = []
    for name in (*REQUIRED_ARTIFACTS, "scenario_definition.json"):
        if not (root / name).is_file():
            errors.append(f"missing_artifact:{name}")
    if errors:
        report = DatasetValidationReport(False, tuple(errors), tuple(warnings), {})
        if strict:
            raise DatasetValidationError(report)
        return report

    try:
        map_payload = _read_json(root / "map.json")
        definition = _read_json(root / "scenario_definition.json")
        robots = _read_csv(root / "robots.csv")
        orders = _read_csv(root / "orders.csv")
        shelves = _read_csv(root / "shelves.csv")
        chargers = _read_csv(root / "chargers.csv")
        items = _read_csv(root / "items.csv")
        events_payload = _read_json(root / "events.json")
    except (OSError, ValueError, json.JSONDecodeError, csv.Error) as exc:
        report = DatasetValidationReport(False, (f"parse_error:{exc}",), tuple(warnings), {})
        if strict:
            raise DatasetValidationError(report) from exc
        return report

    width = int(map_payload.get("width", 0))
    height = int(map_payload.get("height", 0))
    if width <= 0 or height <= 0:
        errors.append("invalid_dimensions")
    obstacles = set(_points(map_payload.get("obstacles", [])))
    if len(obstacles) != len(map_payload.get("obstacles", [])):
        errors.append("duplicate_obstacle_cells")
    out_of_bounds_obstacles = sorted(
        point for point in obstacles if not _inside(point, width, height)
    )
    if out_of_bounds_obstacles:
        errors.append(f"obstacles_out_of_bounds:{out_of_bounds_obstacles[:3]}")
    free = {
        (x, y)
        for x in range(max(0, width))
        for y in range(max(0, height))
        if (x, y) not in obstacles
    }
    reachable_free = _reachable(next(iter(free)), free, width, height) if free else set()
    if len(reachable_free) != len(free):
        errors.append(
            f"disconnected_free_space:{len(reachable_free)}/{len(free)}"
        )

    facility_groups = {
        "workstations": set(_points(map_payload.get("workstations", []))),
        "delivery_points": set(_points(map_payload.get("delivery_points", []))),
        "charging_zones": set(_points(map_payload.get("charging_zones", []))),
    }
    for group_name, group in facility_groups.items():
        if not group:
            errors.append(f"missing_facilities:{group_name}")
        invalid = sorted(point for point in group if point not in free)
        if invalid:
            errors.append(f"invalid_facility_position:{group_name}:{invalid[:3]}")
    facility_names = tuple(facility_groups)
    for left_index, left_name in enumerate(facility_names):
        for right_name in facility_names[left_index + 1 :]:
            overlap = facility_groups[left_name] & facility_groups[right_name]
            if overlap:
                errors.append(f"facility_overlap:{left_name}:{right_name}:{sorted(overlap)}")

    metadata = map_payload.get("metadata", {})
    capacities = metadata.get("resource_capacities", {})
    compatibility_capacities = metadata.get("facility_capacities", {})
    for group_name, group in facility_groups.items():
        group_capacities = capacities.get(group_name, {})
        compatibility_group = compatibility_capacities.get(group_name, {})
        for point in group:
            value = group_capacities.get(_position_key(point))
            if not isinstance(value, int) or value <= 0:
                errors.append(f"invalid_facility_capacity:{group_name}:{point}:{value}")
            if compatibility_group.get(_position_key(point)) != value:
                errors.append(f"facility_capacity_alias_mismatch:{group_name}:{point}")
    charger_capacities = capacities.get("chargers", {})
    for point in facility_groups["charging_zones"]:
        value = charger_capacities.get(_position_key(point))
        if not isinstance(value, int) or value <= 0:
            errors.append(f"invalid_facility_capacity:chargers:{point}:{value}")

    narrow_capacities = metadata.get("narrow_aisle_capacities", {})
    narrow_cells: set[PositionTuple] = set()
    for aisle_index, aisle in enumerate(map_payload.get("narrow_aisles", [])):
        aisle_points = _points(aisle)
        narrow_cells.update(aisle_points)
        invalid = [point for point in aisle_points if point not in free]
        if invalid:
            errors.append(f"blocked_narrow_aisle:{aisle_index}:{invalid[:3]}")
        capacity = narrow_capacities.get(str(aisle_index))
        if not isinstance(capacity, int) or capacity <= 0:
            errors.append(
                f"invalid_narrow_aisle_capacity:{aisle_index}:{capacity}"
            )

    terminal_parking = metadata.get("terminal_parking")
    parking_by_id: dict[str, tuple[PositionTuple, int]] = {}
    parking_points: set[PositionTuple] = set()
    if not isinstance(terminal_parking, dict):
        errors.append("missing_terminal_parking_contract")
        terminal_parking = {}
    if (
        terminal_parking.get("semantics_version")
        != TERMINAL_PARKING_SEMANTICS_VERSION
    ):
        errors.append(
            "invalid_terminal_parking_semantics_version:"
            f"{terminal_parking.get('semantics_version')}"
        )
    if terminal_parking.get("policy") != TERMINAL_PARKING_POLICY:
        errors.append(
            f"invalid_terminal_parking_policy:{terminal_parking.get('policy')}"
        )
    raw_bays = terminal_parking.get("bays")
    if not isinstance(raw_bays, list) or not raw_bays:
        errors.append("missing_terminal_parking_bays")
        raw_bays = []
    facility_cells = set().union(*facility_groups.values())
    congestion_cells = set(_points(map_payload.get("congestion_zones", [])))
    for index, bay in enumerate(raw_bays):
        if not isinstance(bay, dict) or not isinstance(bay.get("position"), dict):
            errors.append(f"invalid_terminal_parking_bay:{index}")
            continue
        parking_id = str(bay.get("parking_id", "")).strip()
        try:
            point = (
                int(bay["position"]["x"]),
                int(bay["position"]["y"]),
            )
            capacity = int(bay.get("capacity", 0))
        except (KeyError, TypeError, ValueError):
            errors.append(f"invalid_terminal_parking_bay:{index}")
            continue
        if not parking_id:
            errors.append(f"blank_terminal_parking_id:{index}")
        elif parking_id in parking_by_id:
            errors.append(f"duplicate_terminal_parking_id:{parking_id}")
        if point in parking_points:
            errors.append(f"duplicate_terminal_parking_position:{point}")
        if point not in free:
            errors.append(f"invalid_terminal_parking_position:{parking_id}:{point}")
        if point in facility_cells:
            errors.append(f"terminal_parking_on_facility:{parking_id}:{point}")
        if point in narrow_cells:
            errors.append(f"terminal_parking_in_narrow_aisle:{parking_id}:{point}")
        if point in congestion_cells:
            errors.append(f"terminal_parking_in_congestion_zone:{parking_id}:{point}")
        if capacity != 1:
            errors.append(
                f"invalid_terminal_parking_capacity:{parking_id}:{capacity}"
            )
        declared_capacity = capacities.get("parking_bays", {}).get(
            _position_key(point)
        )
        if declared_capacity != capacity:
            errors.append(
                "terminal_parking_capacity_map_mismatch:"
                f"{parking_id}:{declared_capacity}:{capacity}"
            )
        parking_by_id[parking_id] = (point, capacity)
        parking_points.add(point)

    try:
        definition_terminal_version = int(
            definition.get("terminal_semantics_version", 0)
        )
    except (TypeError, ValueError):
        definition_terminal_version = 0
    if definition_terminal_version < TERMINAL_PARKING_SEMANTICS_VERSION:
        errors.append(
            "scenario_definition_terminal_semantics_outdated:"
            f"{definition_terminal_version}"
        )
    if definition.get("terminal_parking_policy") != TERMINAL_PARKING_POLICY:
        errors.append("scenario_definition_terminal_parking_policy_mismatch")

    robot_points: list[PositionTuple] = []
    robot_home_parking_ids: list[str] = []
    for robot in robots:
        point = (int(robot["x"]), int(robot["y"]))
        robot_points.append(point)
        if point not in free:
            errors.append(f"invalid_robot_position:{robot.get('robot_id')}:{point}")
        if point in set().union(*facility_groups.values()):
            errors.append(f"robot_on_facility:{robot.get('robot_id')}:{point}")
        if float(robot["battery"]) < 0 or float(robot["battery"]) > 100:
            errors.append(f"invalid_robot_battery:{robot.get('robot_id')}")
        if float(robot["max_payload"]) <= 0:
            errors.append(f"invalid_robot_payload:{robot.get('robot_id')}")
        home_parking_id = str(robot.get("home_parking_id", "")).strip()
        robot_home_parking_ids.append(home_parking_id)
        parking = parking_by_id.get(home_parking_id)
        if parking is None:
            errors.append(
                f"robot_home_parking_missing:{robot.get('robot_id')}:"
                f"{home_parking_id or 'blank'}"
            )
        elif parking[0] != point:
            errors.append(
                f"robot_home_parking_position_mismatch:{robot.get('robot_id')}:"
                f"{home_parking_id}:{point}:{parking[0]}"
            )
    if len(robot_points) != len(set(robot_points)):
        errors.append("duplicate_robot_positions")
    if len(robot_home_parking_ids) != len(set(robot_home_parking_ids)):
        errors.append("duplicate_robot_home_parking_bindings")
    nearest_distances = [
        min(
            abs(point[0] - other[0]) + abs(point[1] - other[1])
            for other in robot_points
            if other != point
        )
        for point in robot_points
        if len(robot_points) > 1
    ]
    minimum_spawn_separation = min(nearest_distances) if nearest_distances else 0
    if len(robot_points) > 1 and minimum_spawn_separation < 2:
        errors.append(f"robot_spawns_not_dispersed:{minimum_spawn_separation}")

    shelf_by_id = {row["shelf_id"]: row for row in shelves}
    item_by_id = {row["item_id"]: row for row in items}
    if len(shelf_by_id) != len(shelves):
        errors.append("duplicate_shelf_ids")
    if len(item_by_id) != len(items):
        errors.append("duplicate_item_ids")
    for shelf in shelves:
        point = (int(shelf["x"]), int(shelf["y"]))
        if point not in free:
            errors.append(f"invalid_shelf_access_position:{shelf['shelf_id']}:{point}")

    max_payload = max((float(row["max_payload"]) for row in robots), default=0.0)
    unreachable_orders = 0
    workstation_points = facility_groups["workstations"]
    for order in orders:
        shelf = shelf_by_id.get(order.get("shelf_id", ""))
        item_id = order.get("item_id", "")
        if shelf is None:
            errors.append(f"order_missing_shelf:{order.get('order_id')}")
            continue
        if item_id not in item_by_id:
            errors.append(f"order_missing_item:{order.get('order_id')}:{item_id}")
        membership = {part for part in shelf.get("item_ids", "").split(";") if part}
        if item_id not in membership:
            errors.append(f"item_not_on_order_shelf:{order.get('order_id')}:{item_id}")
        pickup = (int(order["pickup_x"]), int(order["pickup_y"]))
        shelf_point = (int(shelf["x"]), int(shelf["y"]))
        delivery = (int(order["delivery_x"]), int(order["delivery_y"]))
        if pickup != shelf_point:
            errors.append(f"pickup_not_shelf_position:{order.get('order_id')}")
        if delivery not in workstation_points:
            errors.append(f"delivery_not_workstation:{order.get('order_id')}:{delivery}")
        if float(order["weight"]) > max_payload:
            errors.append(f"order_exceeds_all_robot_payloads:{order.get('order_id')}")
        if (
            pickup not in reachable_free
            or delivery not in reachable_free
            or not any(robot_point in reachable_free for robot_point in robot_points)
        ):
            unreachable_orders += 1
            errors.append(f"unreachable_order_path:{order.get('order_id')}")

    charger_points = {(int(row["x"]), int(row["y"])) for row in chargers}
    if charger_points != facility_groups["charging_zones"]:
        errors.append("charger_csv_map_mismatch")

    event_errors, event_metrics = _validate_registered_events(
        events_payload,
        definition,
        map_payload=map_payload,
        free=free,
        robots=robots,
        orders=orders,
        shelves=shelves,
        chargers=chargers,
        items=items,
        facility_groups=facility_groups,
    )
    errors.extend(event_errors)

    if metadata.get("data_origin") != SYNTHETIC_DATA_ORIGIN:
        errors.append("missing_synthetic_origin")
    if metadata.get("synthetic") is not True or metadata.get("physical_measurement") is not False:
        errors.append("invalid_synthetic_disclosure")
    expected_layout_hash = _compute_layout_hash(map_payload)
    actual_layout_hash = metadata.get("layout_hash")
    if actual_layout_hash != expected_layout_hash:
        errors.append("layout_hash_mismatch")

    expected_artifact_hashes = {
        name: _hash_file(root / name) for name in REQUIRED_ARTIFACTS
    }
    if definition.get("artifact_hashes") != expected_artifact_hashes:
        errors.append("artifact_hash_mismatch")
    expected_dataset_hash = _hash_json(
        {
            "generator_version": definition.get("generator_version"),
            "request": definition.get("request"),
            "artifact_hashes": expected_artifact_hashes,
        }
    )
    if definition.get("dataset_hash") != expected_dataset_hash:
        errors.append("dataset_hash_mismatch")
    if (
        definition.get("data_origin") != SYNTHETIC_DATA_ORIGIN
        or definition.get("physical_measurement") is not False
    ):
        errors.append("scenario_definition_missing_disclosure")
    request = definition.get("request", {})
    if len(robots) != int(request.get("robot_count", -1)):
        errors.append("robot_count_mismatch")
    if len(orders) != int(request.get("order_count", -1)):
        errors.append("order_count_mismatch")

    metrics = {
        "width": width,
        "height": height,
        "obstacle_cells": len(obstacles),
        "free_cells": len(free),
        "connected_free_cells": len(reachable_free),
        "robot_count": len(robots),
        "order_count": len(orders),
        "shelf_count": len(shelves),
        "charger_count": len(chargers),
        "minimum_robot_spawn_manhattan_separation": minimum_spawn_separation,
        "terminal_semantics_version": definition_terminal_version,
        "terminal_parking_policy": terminal_parking.get("policy"),
        "terminal_parking_bay_count": len(parking_by_id),
        "assigned_home_parking_count": len(
            {value for value in robot_home_parking_ids if value}
        ),
        "terminal_parking_narrow_aisle_overlap_count": len(
            parking_points & narrow_cells
        ),
        "unreachable_order_count": unreachable_orders,
        "layout_id": metadata.get("layout_id"),
        "layout_hash": actual_layout_hash,
        "dataset_hash": definition.get("dataset_hash"),
        **event_metrics,
    }
    report = DatasetValidationReport(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        metrics=metrics,
    )
    if strict and not report.valid:
        raise DatasetValidationError(report)
    return report


def build_scenario_requests(
    *,
    topology_ids: Sequence[str] = TOPOLOGY_IDS,
    profile_ids: Sequence[str] = PROFILE_IDS,
    scales: Sequence[ScenarioScale] = tuple(DEFAULT_SCALES.values()),
    seeds: Sequence[int] = (0,),
    event_regime: str = "none",
) -> list[ScenarioRequest]:
    """Build a deterministic case matrix without executing any experiment."""

    return [
        ScenarioRequest(
            topology_id=topology_id,
            profile_id=profile_id,
            scale=scale,
            seed=seed,
            event_regime=event_regime,
        )
        for topology_id in topology_ids
        for profile_id in profile_ids
        for scale in scales
        for seed in seeds
    ]


def generate_dataset_matrix(
    output_root: str | Path,
    requests: Sequence[ScenarioRequest],
) -> list[GeneratedScenario]:
    """Materialize a registered request matrix without running H-MARS."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    scenario_ids = [request.scenario_id for request in requests]
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Scenario request matrix contains duplicate scenario IDs")
    return [
        generate_research_dataset(root / request.scenario_id, request)
        for request in requests
    ]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one deterministic synthetic H-MARS research dataset."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--topology", choices=TOPOLOGY_IDS, required=True)
    parser.add_argument("--profile", choices=PROFILE_IDS, required=True)
    parser.add_argument("--scale", choices=tuple(DEFAULT_SCALES), default="small")
    parser.add_argument("--robots", type=int)
    parser.add_argument("--orders", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--event-regime", choices=EVENT_REGIMES, default="none")
    return parser.parse_args()


def main() -> int:
    """CLI entry point; generation only, never algorithm execution."""

    args = _parse_args()
    if (args.robots is None) != (args.orders is None):
        raise SystemExit("--robots and --orders must be provided together")
    scale = (
        ScenarioScale(
            name=f"custom_{args.robots}_{args.orders}",
            robot_count=args.robots,
            order_count=args.orders,
        )
        if args.robots is not None
        else DEFAULT_SCALES[args.scale]
    )
    generated = generate_research_dataset(
        args.output_dir,
        ScenarioRequest(
            topology_id=args.topology,
            profile_id=args.profile,
            scale=scale,
            seed=args.seed,
            event_regime=args.event_regime,
        ),
    )
    print(
        json.dumps(
            {
                "scenario_id": generated.scenario_id,
                "dataset_dir": str(generated.dataset_dir.resolve()),
                "layout_id": generated.layout_id,
                "layout_hash": generated.layout_hash,
                "dataset_hash": generated.dataset_hash,
                "valid": generated.validation.valid,
                "data_origin": SYNTHETIC_DATA_ORIGIN,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
