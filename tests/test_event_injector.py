"""Tests for EventInjector."""

from hmars.core.enums import EventType
from hmars.core.models import SimulationEvent
from hmars.simulation.event_injector import EventInjector


def test_event_injector_once_by_time() -> None:
    event = SimulationEvent(event_id="e1", event_type=EventType.ROBOT_FAULT, trigger_time=2, target_id="r1", description="fault")
    injector = EventInjector([event])

    assert injector.get_events_at(1) == []
    assert injector.get_events_at(2) == [event]
    assert injector.get_events_at(2) == []
    assert injector.has_pending_events() is False
