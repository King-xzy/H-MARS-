"""Tests for WES order-to-task conversion."""

from hmars.data.repository import WarehouseRepository
from hmars.wes.task_builder import TaskBuilder, build_task_summary


def test_build_task_from_order_contains_required_metadata() -> None:
    """A WES task should preserve order fields and priority metadata."""

    state = WarehouseRepository("data/sample").load_state()
    order = state.orders[0]
    builder = TaskBuilder(current_time=10)
    task = builder.build_task_from_order(order)

    assert task.task_id == f"task_{order.order_id}"
    assert task.order_id == order.order_id
    assert task.pickup_location == order.pickup_location
    assert task.delivery_location == order.delivery_location
    assert task.required_payload == order.weight
    assert task.priority == order.priority
    assert task.deadline == order.deadline
    assert task.metadata["order_type"] == order.order_type
    assert "effective_priority" in task.metadata
    assert "deadline_urgency" in task.metadata
    assert "waiting_compensation" in task.metadata


def test_build_tasks_from_orders_and_summary() -> None:
    """TaskBuilder should build one task per order and summarize all tasks."""

    state = WarehouseRepository("data/sample").load_state()
    builder = TaskBuilder(current_time=10)
    tasks = builder.build_tasks_from_orders(state.orders)
    summary = build_task_summary(tasks)

    assert len(tasks) == len(state.orders)
    assert summary["task_count"] == len(state.orders)
    assert summary["urgent_task_count"] > 0
    assert summary["heavy_task_count"] > 0
    assert summary["fragile_task_count"] > 0
    assert summary["normal_task_count"] > 0
    assert summary["average_priority"] > 0
    assert summary["min_deadline"] <= summary["max_deadline"]
    assert summary["total_required_payload"] > 0
