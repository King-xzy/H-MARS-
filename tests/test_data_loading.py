"""Tests for H-MARS sample data loading."""

from hmars.data.loaders import load_warehouse_state


def test_load_warehouse_state_from_sample_data() -> None:
    """The sample dataset should load into a complete WarehouseState."""

    state = load_warehouse_state("data/sample")

    assert len(state.orders) >= 40
    assert len(state.robots) >= 8
    assert state.warehouse_map.width == 30
    assert state.warehouse_map.height == 30
    assert len(state.rules) >= 10
    assert len(state.warehouse_map.obstacles) >= 40
