"""Deterministic simulation clock."""


class SimulationClock:
    """Integer time-step clock."""

    def __init__(self, start_time: int = 0, end_time: int = 200):
        """Create clock."""

        self.start_time = start_time
        self.end_time = end_time
        self.time_step = start_time

    def tick(self) -> int:
        """Advance and return current time."""

        value = self.time_step
        self.time_step += 1
        return value

    def current(self) -> int:
        """Return current time."""

        return self.time_step

    def is_finished(self) -> bool:
        """Return whether clock passed end time."""

        return self.time_step > self.end_time

    def reset(self):
        """Reset clock."""

        self.time_step = self.start_time
