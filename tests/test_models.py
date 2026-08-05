"""Tests for H-MARS core Pydantic models."""

import pytest
from pydantic import ValidationError

from hmars.core.enums import OrderType, RobotStatus
from hmars.core.models import Charger, Order, Position, Robot, WarehouseMap, WarehouseState


def test_position_robot_order_map_state_json_serialization() -> None:
    """Core models should instantiate and serialize to JSON."""

    position = Position(x=1, y=2)
    robot = Robot(robot_id="robot_test", position=position, battery=80, max_payload=10)
    order = Order(
        order_id="order_test",
        item_id="item_test",
        shelf_id="shelf_test",
        pickup_location=Position(x=3, y=4),
        delivery_location=Position(x=5, y=6),
        priority=5,
        deadline=60,
        weight=1.5,
        order_type=OrderType.NORMAL,
    )
    warehouse_map = WarehouseMap(
        width=30,
        height=30,
        obstacles=[Position(x=10, y=10)],
        narrow_aisles=[[Position(x=8, y=1), Position(x=8, y=2)]],
        workstations=[Position(x=2, y=27)],
        delivery_points=[Position(x=27, y=27)],
        charging_zones=[Position(x=1, y=28)],
        congestion_zones=[Position(x=14, y=14)],
    )
    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[order],
        robots=[robot],
        shelves=[],
        chargers=[],
        items=[],
    )

    json_payload = state.model_dump_json()
    assert "robot_test" in json_payload
    assert "order_test" in json_payload
    assert robot.status == RobotStatus.IDLE


@pytest.mark.parametrize(
    "charging_rate",
    [0, -1, float("nan"), float("inf"), float("-inf")],
)
def test_charger_rejects_nonpositive_or_nonfinite_rate(
    charging_rate: float,
) -> None:
    with pytest.raises(ValidationError, match="finite and greater than zero"):
        Charger(
            charger_id="charger_invalid",
            position=Position(x=0, y=0),
            charging_rate=charging_rate,
        )


def test_charger_accepts_positive_finite_rate() -> None:
    charger = Charger(
        charger_id="charger_valid",
        position=Position(x=0, y=0),
        charging_rate=1.5,
    )

    assert charger.charging_rate == 1.5
