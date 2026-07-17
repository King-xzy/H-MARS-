"""Priority scoring utilities for WES order planning."""

from __future__ import annotations

from hmars.core.enums import OrderType
from hmars.core.models import Order


def calculate_deadline_urgency(deadline: int, current_time: int) -> float:
    """Return deadline urgency in [0.0, 1.0], where closer deadlines score higher."""

    remaining_time = deadline - current_time
    if remaining_time <= 0:
        return 1.0
    if remaining_time >= 100:
        return 0.0
    return _clamp(1.0 - remaining_time / 100.0)


def calculate_waiting_compensation(created_time: int, current_time: int, max_wait: int = 100) -> float:
    """Return waiting-time compensation in [0.0, 1.0] to prevent starvation."""

    if max_wait <= 0:
        return 1.0
    waiting_time = max(0, current_time - created_time)
    return _clamp(waiting_time / max_wait)


def calculate_order_type_boost(order_type: OrderType) -> float:
    """Return deterministic business boost by order type."""

    boosts = {
        OrderType.URGENT: 1.0,
        OrderType.FRAGILE: 0.6,
        OrderType.HEAVY: 0.5,
        OrderType.NORMAL: 0.2,
    }
    return boosts[OrderType(order_type)]


def calculate_effective_priority(order: Order, current_time: int) -> float:
    """Calculate normalized WES effective priority for one order."""

    normalized_priority = _clamp(order.priority / 10.0)
    deadline_urgency = calculate_deadline_urgency(order.deadline, current_time)
    waiting_compensation = calculate_waiting_compensation(order.created_time, current_time)
    order_type_boost = calculate_order_type_boost(OrderType(order.order_type))
    score = (
        0.40 * normalized_priority
        + 0.30 * deadline_urgency
        + 0.20 * order_type_boost
        + 0.10 * waiting_compensation
    )
    return round(_clamp(score), 4)


def rank_orders(orders: list[Order], current_time: int) -> list[tuple[Order, float]]:
    """Rank orders by effective priority descending, then earlier deadline."""

    ranked = [(order, calculate_effective_priority(order, current_time)) for order in orders]
    return sorted(ranked, key=lambda item: (-item[1], item[0].deadline, item[0].created_time, item[0].order_id))


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))
