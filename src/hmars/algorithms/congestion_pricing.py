"""Congestion pricing for planned warehouse robot paths."""

from __future__ import annotations

from statistics import mean

from hmars.core.models import Position, RobotPath, WarehouseMap
from hmars.utils.geometry import manhattan_distance, position_to_tuple


class CongestionPricing:
    """Compute location costs based on occupancy and warehouse risk zones."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        base_cost: float = 1.0,
        congestion_weight: float = 0.5,
        narrow_aisle_weight: float = 1.0,
        charger_zone_weight: float = 0.8,
        workstation_weight: float = 0.6,
    ):
        """Create a congestion pricing model."""

        self.warehouse_map = warehouse_map
        self.base_cost = base_cost
        self.congestion_weight = congestion_weight
        self.narrow_aisle_weight = narrow_aisle_weight
        self.charger_zone_weight = charger_zone_weight
        self.workstation_weight = workstation_weight
        self.narrow_cells = {position_to_tuple(p) for aisle in warehouse_map.narrow_aisles for p in aisle}
        self.charger_cells = {position_to_tuple(p) for p in warehouse_map.charging_zones}
        self.workstation_cells = {position_to_tuple(p) for p in warehouse_map.workstations + warehouse_map.delivery_points}
        self.congestion_cells = {position_to_tuple(p) for p in warehouse_map.congestion_zones}

    def compute_position_costs(self, paths: list[RobotPath]) -> dict[tuple[int, int], float]:
        """Compute per-position congestion cost from path occupancy frequency."""

        counts: dict[tuple[int, int], int] = {}
        for path in paths:
            for step in path.path:
                key = position_to_tuple(step.position)
                counts[key] = counts.get(key, 0) + 1
        costs: dict[tuple[int, int], float] = {}
        for key, count in counts.items():
            cost = self.base_cost + count * self.congestion_weight
            if key in self.narrow_cells:
                cost += self.narrow_aisle_weight
            if key in self.charger_cells or self._near_any(key, self.charger_cells):
                cost += self.charger_zone_weight
            if key in self.workstation_cells or self._near_any(key, self.workstation_cells):
                cost += self.workstation_weight
            if key in self.congestion_cells:
                cost += self.congestion_weight
            costs[key] = round(cost, 4)
        return costs

    def get_cost(self, position: Position, position_costs: dict[tuple[int, int], float]) -> float:
        """Return a position cost or base cost if absent."""

        return position_costs.get(position_to_tuple(position), self.base_cost)

    def summarize_congestion(self, position_costs: dict[tuple[int, int], float]) -> dict[str, object]:
        """Summarize congestion costs and hotspot categories."""

        values = list(position_costs.values())
        top = sorted(position_costs.items(), key=lambda item: (-item[1], item[0]))[:10]
        return {
            "average_cost": round(mean(values), 4) if values else 0.0,
            "max_cost": max(values) if values else 0.0,
            "hotspot_count": sum(cost > self.base_cost + self.congestion_weight for cost in values),
            "top_hotspots": [
                {"position": {"x": key[0], "y": key[1]}, "cost": cost}
                for key, cost in top
            ],
            "narrow_aisle_hotspot_count": sum(key in self.narrow_cells for key in position_costs),
            "charger_hotspot_count": sum(key in self.charger_cells or self._near_any(key, self.charger_cells) for key in position_costs),
            "workstation_hotspot_count": sum(
                key in self.workstation_cells or self._near_any(key, self.workstation_cells)
                for key in position_costs
            ),
        }

    def _near_any(self, key: tuple[int, int], cells: set[tuple[int, int]]) -> bool:
        position = Position(x=key[0], y=key[1])
        return any(manhattan_distance(position, Position(x=x, y=y)) <= 1 for x, y in cells)
