"""Repository facade for loading, validating, and summarizing warehouse state."""

from __future__ import annotations

from hmars.core.enums import OrderType, RobotStatus
from hmars.core.models import WarehouseState
from hmars.data.loaders import load_warehouse_state
from hmars.data.validators import validate_all


class WarehouseRepository:
    """Data access boundary for H-MARS warehouse state."""

    def __init__(self, data_dir: str):
        """Create a repository rooted at a data directory."""

        self.data_dir = data_dir
        self._state: WarehouseState | None = None

    def load_state(self) -> WarehouseState:
        """Load and cache the current warehouse state."""

        self._state = load_warehouse_state(self.data_dir)
        return self._state

    def validate(self) -> list[str]:
        """Validate the cached state, loading it first when needed."""

        state = self._state or self.load_state()
        return validate_all(state)

    def summarize(self) -> dict[str, object]:
        """Return an operational summary for dashboard and workflow output."""

        state = self._state or self.load_state()
        low_battery_threshold = 30.0
        return {
            "map_size": f"{state.warehouse_map.width}x{state.warehouse_map.height}",
            "order_count": len(state.orders),
            "robot_count": len(state.robots),
            "shelf_count": len(state.shelves),
            "charger_count": len(state.chargers),
            "item_count": len(state.items),
            "event_count": len(state.events),
            "rule_count": len(state.rules),
            "idle_robot_count": sum(robot.status == RobotStatus.IDLE for robot in state.robots),
            "fault_robot_count": sum(robot.status == RobotStatus.FAULT for robot in state.robots),
            "low_battery_robot_count": sum(robot.battery < low_battery_threshold for robot in state.robots),
            "urgent_order_count": sum(order.order_type == OrderType.URGENT for order in state.orders),
            "heavy_order_count": sum(order.order_type == OrderType.HEAVY for order in state.orders),
            "fragile_order_count": sum(order.order_type == OrderType.FRAGILE for order in state.orders),
        }
