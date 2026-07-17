"""Repository-level data validators for H-MARS warehouse states."""

from __future__ import annotations

from hmars.core.enums import OrderType, RobotStatus
from hmars.core.models import Position, WarehouseState


def validate_positions_within_map(state: WarehouseState) -> list[str]:
    """Validate positions for map entities, robots, shelves, chargers, and orders."""

    warnings: list[str] = []
    width = state.warehouse_map.width
    height = state.warehouse_map.height

    checks: list[tuple[str, Position]] = []
    checks.extend((f"obstacle[{idx}]", p) for idx, p in enumerate(state.warehouse_map.obstacles))
    checks.extend((f"robot[{robot.robot_id}]", robot.position) for robot in state.robots)
    checks.extend((f"shelf[{shelf.shelf_id}]", shelf.position) for shelf in state.shelves)
    checks.extend((f"charger[{charger.charger_id}]", charger.position) for charger in state.chargers)
    for order in state.orders:
        checks.append((f"order[{order.order_id}].pickup", order.pickup_location))
        checks.append((f"order[{order.order_id}].delivery", order.delivery_location))

    for label, position in checks:
        if not (0 <= position.x < width and 0 <= position.y < height):
            warnings.append(f"{label} position out of map bounds: ({position.x}, {position.y})")
    return warnings


def validate_robot_payloads(state: WarehouseState) -> list[str]:
    """Validate robot current load and heavy order feasibility."""

    warnings: list[str] = []
    max_robot_payload = max((robot.max_payload for robot in state.robots), default=0.0)
    for robot in state.robots:
        if robot.current_load > robot.max_payload:
            warnings.append(
                f"robot[{robot.robot_id}] current load {robot.current_load} exceeds max payload {robot.max_payload}"
            )
    for order in state.orders:
        if order.order_type == OrderType.HEAVY and order.weight > max_robot_payload:
            warnings.append(
                f"order[{order.order_id}] heavy weight {order.weight} exceeds all robot payload capacities"
            )
    return warnings


def validate_orders_reference_existing_shelves(state: WarehouseState) -> list[str]:
    """Validate that every order references an existing shelf."""

    shelf_ids = {shelf.shelf_id for shelf in state.shelves}
    return [
        f"order[{order.order_id}] references missing shelf {order.shelf_id}"
        for order in state.orders
        if order.shelf_id not in shelf_ids
    ]


def validate_orders_reference_existing_items(state: WarehouseState) -> list[str]:
    """Validate that every order references an existing item."""

    item_ids = {item.item_id for item in state.items}
    warnings = [
        f"order[{order.order_id}] references missing item {order.item_id}"
        for order in state.orders
        if order.item_id not in item_ids
    ]
    shelf_items = {shelf.shelf_id: set(shelf.item_ids) for shelf in state.shelves}
    for order in state.orders:
        if order.shelf_id in shelf_items and order.item_id not in shelf_items[order.shelf_id]:
            warnings.append(
                f"order[{order.order_id}] item {order.item_id} is not listed on shelf {order.shelf_id}"
            )
    return warnings


def validate_chargers_not_on_obstacles(state: WarehouseState) -> list[str]:
    """Validate that chargers are not placed on obstacle cells."""

    obstacle_positions = {(position.x, position.y) for position in state.warehouse_map.obstacles}
    warnings: list[str] = []
    for charger in state.chargers:
        if (charger.position.x, charger.position.y) in obstacle_positions:
            warnings.append(f"charger[{charger.charger_id}] is placed on an obstacle")
    return warnings


def validate_all(state: WarehouseState) -> list[str]:
    """Run all baseline validators and return warning/error strings."""

    warnings: list[str] = []
    warnings.extend(validate_positions_within_map(state))
    warnings.extend(validate_robot_payloads(state))
    warnings.extend(validate_orders_reference_existing_shelves(state))
    warnings.extend(validate_orders_reference_existing_items(state))
    warnings.extend(validate_chargers_not_on_obstacles(state))
    warnings.extend(_validate_operational_consistency(state))
    return warnings


def _validate_operational_consistency(state: WarehouseState) -> list[str]:
    warnings: list[str] = []
    for robot in state.robots:
        if robot.status == RobotStatus.FAULT and robot.assigned_task_id:
            warnings.append(
                f"robot[{robot.robot_id}] is faulted but still has assigned task {robot.assigned_task_id}"
            )
    return warnings
