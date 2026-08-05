"""Tests for EventHandler."""

from hmars.core.enums import EventType, RobotStatus, TaskStatus
from hmars.core.models import (
    Charger,
    PathStep,
    Position,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    SimulationEvent,
    WarehouseMap,
    WarehouseState,
)
from hmars.simulation.event_handlers import EventHandler
from hmars.simulation.execution_engine import ExecutionEngine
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


def test_event_handler_does_not_claim_unmaterialized_urgent_order() -> None:
    handler = EventHandler()
    store = _store()
    battery = SimulationEvent(event_id="e2", event_type=EventType.BATTERY_DROP, trigger_time=1, target_id="r1", description="drop", payload={})
    urgent = SimulationEvent(event_id="e3", event_type=EventType.URGENT_ORDER_INSERTED, trigger_time=1, description="urgent")
    result = handler.handle_event(battery, store, SchedulePlan(plan_id="p", strategy_name="s", assignments=[]))
    urgent_result = handler.handle_event(urgent, store, SchedulePlan(plan_id="p", strategy_name="s", assignments=[]))
    assert result.applied
    assert store.get_robot("r1").battery < 50
    assert urgent_result.applied is False
    assert urgent_result.metadata["materialization_required"] is True
    assert handler.should_trigger_replan(urgent, urgent_result) is None


def test_blocked_aisle_ignores_path_segment_that_is_already_in_the_past() -> None:
    handler = EventHandler()
    plan = SchedulePlan(
        plan_id="p",
        strategy_name="s",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                path=RobotPath(
                    robot_id="r1",
                    path=[
                        PathStep(t=1, position=Position(x=1, y=0)),
                        PathStep(t=2, position=Position(x=2, y=0)),
                        PathStep(t=3, position=Position(x=3, y=0)),
                    ],
                    distance=2,
                    estimated_time=2,
                ),
            )
        ],
    )
    past = SimulationEvent(
        event_id="past",
        event_type=EventType.AISLE_BLOCKED,
        trigger_time=3,
        description="past cell",
        payload={"blocked_position": {"x": 1, "y": 0}},
    )
    future = SimulationEvent(
        event_id="future",
        event_type=EventType.AISLE_BLOCKED,
        trigger_time=2,
        description="future cell",
        payload={"blocked_position": {"x": 3, "y": 0}},
    )
    current = SimulationEvent(
        event_id="current",
        event_type=EventType.AISLE_BLOCKED,
        trigger_time=2,
        description="already executed current cell",
        payload={"blocked_position": {"x": 2, "y": 0}},
    )

    past_result = handler.handle_event(past, _store(), plan)
    future_result = handler.handle_event(future, _store(), plan)
    current_result = handler.handle_event(current, _store(), plan)

    assert past_result.metadata["paths_affected"] == []
    assert handler.should_trigger_replan(past, past_result) is None
    assert future_result.metadata["paths_affected"] == ["r1"]
    assert handler.should_trigger_replan(future, future_result) is not None
    assert current_result.metadata["paths_affected"] == []
    assert handler.should_trigger_replan(current, current_result) is None


def test_charger_occupied_duration_covers_post_event_execution_ticks() -> None:
    position = Position(x=0, y=0)
    warehouse_map = WarehouseMap(
        width=2,
        height=2,
        obstacles=[],
        narrow_aisles=[],
        workstations=[],
        delivery_points=[],
        charging_zones=[position],
        congestion_zones=[],
    )
    store = RuntimeStateStore(
        [],
        [],
        warehouse_state=WarehouseState(
            warehouse_map=warehouse_map,
            orders=[],
            robots=[],
            shelves=[],
            chargers=[Charger(charger_id="c1", position=position)],
            items=[],
        ),
    )
    event = SimulationEvent(
        event_id="occupied",
        event_type=EventType.CHARGER_OCCUPIED,
        trigger_time=0,
        target_id="c1",
        description="one post-event tick",
        payload={"duration": 1},
    )

    result = EventHandler().handle_event(
        event,
        store,
        SchedulePlan(plan_id="p", strategy_name="s", assignments=[]),
    )

    assert result.metadata["occupied_until"] == 2
    assert store.charging_resources_at((0, 0), 1) == []
    assert len(store.charging_resources_at((0, 0), 2)) == 1


def test_blocked_aisle_is_persisted_and_execution_waits_instead_of_crossing() -> None:
    """A failed replan must not let the retained plan traverse a closed cell."""

    store = RuntimeStateStore(
        [
            RuntimeRobotState(
                robot_id="r1",
                position=Position(x=0, y=0),
                battery=50,
                status=RobotStatus.IDLE,
            )
        ],
        [
            RuntimeTaskState(
                task_id="t1",
                order_id="o1",
                assigned_robot_id="r1",
                status=TaskStatus.ASSIGNED,
                pickup_location=Position(x=1, y=0),
                delivery_location=Position(x=2, y=0),
            )
        ],
    )
    plan = SchedulePlan(
        plan_id="retained",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="t1",
                order_id="o1",
                robot_id="r1",
                planned_start_time=0,
                planned_end_time=2,
                path=RobotPath(
                    robot_id="r1",
                    path=[
                        PathStep(t=0, position=Position(x=0, y=0)),
                        PathStep(t=1, position=Position(x=1, y=0)),
                        PathStep(t=2, position=Position(x=2, y=0)),
                    ],
                    distance=2,
                    estimated_time=2,
                ),
            )
        ],
        metrics={
            "task_service_start_times": {"t1": 0},
            "task_service_end_times": {"t1": 2},
        },
    )
    event = SimulationEvent(
        event_id="closed",
        event_type=EventType.AISLE_BLOCKED,
        trigger_time=0,
        description="closed cell",
        payload={"blocked_cells": [{"x": 1, "y": 0}]},
    )

    result = EventHandler().handle_event(event, store, plan)
    first_notes = ExecutionEngine().step(1, plan, store)
    second_notes = ExecutionEngine().step(2, plan, store)

    assert result.applied is True
    assert result.metadata["blocked_cells_added"] == [{"x": 1, "y": 0}]
    assert store.is_cell_blocked(Position(x=1, y=0)) is True
    assert store.get_robot("r1").position == Position(x=0, y=0)
    assert any("dynamic blocked cell" in note for note in first_notes)
    assert any("discontinuous" in note for note in second_notes)
