"""Simulation event injector."""

from __future__ import annotations

from hmars.core.models import SimulationEvent


class EventInjector:
    """Return events at trigger time once."""

    def __init__(self, events: list[SimulationEvent]):
        """Create injector."""

        self.events = sorted(events, key=lambda event: event.trigger_time)
        self.triggered: set[str] = set()

    def get_events_at(self, time_step: int) -> list[SimulationEvent]:
        """Return untriggered events for time_step."""

        result = [event for event in self.events if event.trigger_time == time_step and event.event_id not in self.triggered]
        for event in result:
            self.triggered.add(event.event_id)
        return result

    def has_pending_events(self) -> bool:
        """Return whether untriggered events remain."""

        return any(event.event_id not in self.triggered for event in self.events)
