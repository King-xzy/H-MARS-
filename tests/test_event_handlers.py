"""Tests for EventHandler."""

from hmars.core.enums import EventType, RobotStatus, TaskStatus
from hmars.core.models import Position, SchedulePlan, SimulationEvent
from hmars.simulation.event_handlers import EventHandler
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState


def _store():
    return RuntimeStateStore(
        [RuntimeRobotState(robot_id="r1", position=Position(x=0, y=0), battery=50, status=RobotStatus.BUSY, current_task_id="t1")],
        [RuntimeTaskState(task_id="t1", status=TaskStatus.RUNNING)],
    )


def test_event_handler_robot_fault_and_replan() -> None:
    handler = EventHandler()
    event = SimulationEvent(event_id="e1", event_type=EventType.ROBOT_FAULT, trigger_time=1, target_id="r1", description="fault")
    result = handler.handle_event(event, _store(), SchedulePlan(plan_id="p", strategy_name="s", assignments=[]))
    trigger = handler.should_trigger_replan(event, result)
    assert result.applied
    assert trigger is not None


def test_event_handler_battery_drop_and_urgent_missing_payload() -> None:
    handler = EventHandler()
    store = _store()
    battery = SimulationEvent(event_id="e2", event_type=EventType.BATTERY_DROP, trigger_time=1, target_id="r1", description="drop", payload={})
    urgent = SimulationEvent(event_id="e3", event_type=EventType.URGENT_ORDER_INSERTED, trigger_time=1, description="urgent")
    result = handler.handle_event(battery, store, SchedulePlan(plan_id="p", strategy_name="s", assignments=[]))
    urgent_result = handler.handle_event(urgent, store, SchedulePlan(plan_id="p", strategy_name="s", assignments=[]))
    assert result.applied
    assert store.get_robot("r1").battery < 50
    assert handler.should_trigger_replan(urgent, urgent_result)
