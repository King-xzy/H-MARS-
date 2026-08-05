"""Deterministic selection of physically registered, reachable chargers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from hmars.algorithms.path_planner import AStarPathPlanner
from hmars.core.enums import ChargerStatus
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import Charger, Position, WarehouseMap


ChargerSelectionPolicy = Literal["available_registered_reachable_static_astar_v1"]
STATIC_CHARGER_SELECTION_POLICY: ChargerSelectionPolicy = (
    "available_registered_reachable_static_astar_v1"
)


@dataclass(frozen=True, slots=True)
class ReachableCharger:
    """One eligible charger together with reproducible static-path evidence."""

    charger: Charger
    path_distance: int
    path: tuple[Position, ...]
    policy: ChargerSelectionPolicy = STATIC_CHARGER_SELECTION_POLICY

    @property
    def selection_key(self) -> tuple[int, str, int, int]:
        """Return the complete deterministic ranking key used by the policy."""

        return (
            self.path_distance,
            self.charger.charger_id,
            self.charger.position.x,
            self.charger.position.y,
        )


def rank_reachable_chargers(
    origin: Position,
    chargers: list[Charger],
    warehouse_map: WarehouseMap,
) -> tuple[ReachableCharger, ...]:
    """Rank available, registered, statically reachable physical chargers.

    A charger is eligible only when its current status is ``AVAILABLE`` and its
    exact physical position is registered in ``warehouse_map.charging_zones``.
    Static A* supplies both the auditable path and its edge distance.  Candidates
    that are blocked, outside the map, or disconnected are excluded.
    """

    registered_zones = {(position.x, position.y) for position in warehouse_map.charging_zones}
    planner = AStarPathPlanner(warehouse_map)
    ranked: list[ReachableCharger] = []
    charger_id_counts = Counter(charger.charger_id for charger in chargers)

    for charger in chargers:
        if charger_id_counts[charger.charger_id] != 1:
            # An identity used by more than one physical record cannot be
            # bound deterministically and is therefore not eligible.
            continue
        charger_position = (charger.position.x, charger.position.y)
        if ChargerStatus(charger.status) != ChargerStatus.AVAILABLE:
            continue
        if charger_position not in registered_zones:
            continue

        try:
            path = tuple(planner.plan_positions(origin, charger.position))
        except PathPlanningError:
            continue

        ranked.append(
            ReachableCharger(
                charger=charger,
                path_distance=max(0, len(path) - 1),
                path=path,
            )
        )

    ranked.sort(key=lambda candidate: candidate.selection_key)
    return tuple(ranked)


def select_nearest_reachable_charger(
    origin: Position,
    chargers: list[Charger],
    warehouse_map: WarehouseMap,
) -> ReachableCharger | None:
    """Return the first deterministically ranked charger, or ``None``."""

    ranked = rank_reachable_chargers(origin, chargers, warehouse_map)
    return ranked[0] if ranked else None
