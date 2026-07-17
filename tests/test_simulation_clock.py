"""Tests for SimulationClock."""

from hmars.simulation.simulation_clock import SimulationClock


def test_simulation_clock_tick_finish_and_reset() -> None:
    clock = SimulationClock(start_time=0, end_time=1)
    assert clock.current() == 0
    assert clock.tick() == 0
    assert clock.tick() == 1
    assert clock.is_finished()
    clock.reset()
    assert clock.current() == 0
