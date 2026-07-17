"""Tests for right-of-way decisions."""

from hmars.algorithms.right_of_way import RightOfWayManager
from hmars.core.enums import OrderType
from hmars.core.models import Conflict, Position, ScheduleAssignment, Task


def test_right_of_way_grants_higher_priority_task() -> None:
    """Higher priority or urgent tasks should receive higher right-of-way scores."""

    task_high = Task(
        task_id="task_high",
        order_id="order_high",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=1),
        required_payload=1,
        priority=9,
        deadline=20,
        metadata={"order_type": OrderType.URGENT.value},
    )
    task_low = Task(
        task_id="task_low",
        order_id="order_low",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=1),
        required_payload=1,
        priority=2,
        deadline=100,
        metadata={"order_type": OrderType.NORMAL.value},
    )
    assignments = [
        ScheduleAssignment(task_id="task_high", order_id="order_high", robot_id="robot_high", score=0.8),
        ScheduleAssignment(task_id="task_low", order_id="order_low", robot_id="robot_low", score=0.3),
    ]
    conflict = Conflict(
        conflict_id="conflict_test",
        conflict_type="vertex",
        robot_ids=["robot_high", "robot_low"],
        time_step=5,
        position=Position(x=1, y=1),
        description="test conflict",
    )

    decision = RightOfWayManager().decide_for_conflict(conflict, assignments, [task_high, task_low])

    assert decision.granted_robot_id == "robot_high"
    assert decision.priority_scores["robot_high"] > decision.priority_scores["robot_low"]
    assert decision.recommended_action
