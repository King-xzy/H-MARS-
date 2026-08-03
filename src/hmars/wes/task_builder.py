"""Order-to-task conversion for the H-MARS WES layer."""

from __future__ import annotations

from statistics import mean
from typing import Any

from hmars.core.enums import OrderType
from hmars.core.models import Order, Task
from hmars.wes.priority import (
    calculate_deadline_urgency,
    calculate_effective_priority,
    calculate_waiting_compensation,
)


class TaskBuilder:
    """Build executable robot tasks from business orders."""

    def __init__(self, current_time: int = 0):
        """Create a task builder using a scheduling time reference."""

        self.current_time = current_time

    def build_task_from_order(self, order: Order) -> Task:
        """Convert one Order into one executable Task with WES metadata."""

        deadline_urgency = calculate_deadline_urgency(order.deadline, self.current_time)
        waiting_compensation = calculate_waiting_compensation(order.created_time, self.current_time)
        effective_priority = calculate_effective_priority(order, self.current_time)
        return Task(
            task_id=f"task_{order.order_id}",
            order_id=order.order_id,
            pickup_location=order.pickup_location,
            delivery_location=order.delivery_location,
            required_payload=order.weight,
            priority=order.priority,
            deadline=order.deadline,
            metadata={
                "order_type": OrderType(order.order_type).value,
                "effective_priority": effective_priority,
                "deadline_urgency": round(deadline_urgency, 4),
                "waiting_compensation": round(waiting_compensation, 4),
                "source_order_id": order.order_id,
                "created_by": "WES.TaskBuilder",
                "item_id": order.item_id,
                "shelf_id": order.shelf_id,
                "created_time": order.created_time,
                "release_time": order.created_time,
                "process_flow": [
                    "storage_shelf_pickup",
                    "amr_transport",
                    "workstation_processing",
                    "automated_delivery_handoff",
                ],
                "workstation_location": order.delivery_location.model_dump(mode="json"),
                "handling_requirements": {
                    "fragile": OrderType(order.order_type) == OrderType.FRAGILE,
                    "heavy": OrderType(order.order_type) == OrderType.HEAVY,
                    "priority": order.priority,
                    "deadline": order.deadline,
                },
                "workflow_semantics": "AMR execution ends at the workstation; fixed automation owns final delivery handoff.",
            },
        )

    def build_tasks_from_orders(self, orders: list[Order]) -> list[Task]:
        """Build tasks for all orders, ranked by effective business priority."""

        tasks = [self.build_task_from_order(order) for order in orders]
        return sorted(tasks, key=_task_sort_key)


def build_task_summary(tasks: list[Task]) -> dict[str, Any]:
    """Build a structured summary for WES-generated tasks."""

    effective_priorities = [_effective_priority(task) for task in tasks]
    deadlines = [task.deadline for task in tasks]
    return {
        "task_count": len(tasks),
        "urgent_task_count": _count_by_order_type(tasks, OrderType.URGENT),
        "heavy_task_count": _count_by_order_type(tasks, OrderType.HEAVY),
        "fragile_task_count": _count_by_order_type(tasks, OrderType.FRAGILE),
        "normal_task_count": _count_by_order_type(tasks, OrderType.NORMAL),
        "average_priority": round(mean(effective_priorities), 4) if effective_priorities else 0.0,
        "min_deadline": min(deadlines) if deadlines else None,
        "max_deadline": max(deadlines) if deadlines else None,
        "total_required_payload": round(sum(task.required_payload for task in tasks), 4),
    }


def _count_by_order_type(tasks: list[Task], order_type: OrderType) -> int:
    return sum(task.metadata.get("order_type") == order_type.value for task in tasks)


def _effective_priority(task: Task) -> float:
    return float(task.metadata.get("effective_priority", 0.0))


def _task_sort_key(task: Task) -> tuple[float, int, str]:
    return (-_effective_priority(task), task.deadline, task.task_id)
