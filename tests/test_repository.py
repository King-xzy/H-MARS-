"""Tests for the H-MARS warehouse repository facade."""

from hmars.data.repository import WarehouseRepository


def test_repository_summary_and_validation() -> None:
    """Repository should summarize and validate loaded warehouse data."""

    repository = WarehouseRepository("data/sample")
    repository.load_state()
    summary = repository.summarize()
    validation_messages = repository.validate()

    required_fields = {
        "map_size",
        "order_count",
        "robot_count",
        "shelf_count",
        "charger_count",
        "item_count",
        "event_count",
        "rule_count",
        "idle_robot_count",
        "fault_robot_count",
        "low_battery_robot_count",
        "urgent_order_count",
        "heavy_order_count",
        "fragile_order_count",
    }
    assert required_fields.issubset(summary.keys())
    assert isinstance(validation_messages, list)
    assert summary["urgent_order_count"] > 0
    assert summary["fault_robot_count"] > 0
    assert summary["low_battery_robot_count"] > 0
