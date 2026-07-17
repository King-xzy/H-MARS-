"""Tests for congestion pricing."""

from hmars.algorithms.congestion_pricing import CongestionPricing
from hmars.core.models import PathStep, Position, RobotPath
from hmars.data.repository import WarehouseRepository


def test_congestion_pricing_hotspots_and_weighted_zones() -> None:
    """High-frequency and weighted positions should receive higher costs."""

    state = WarehouseRepository("data/sample").load_state()
    narrow_position = state.warehouse_map.narrow_aisles[0][0]
    normal_position = Position(x=0, y=0)
    path = RobotPath(
        robot_id="robot_a",
        path=[
            PathStep(t=0, position=narrow_position),
            PathStep(t=1, position=narrow_position),
            PathStep(t=2, position=normal_position),
        ],
        distance=2,
        estimated_time=2,
    )
    pricing = CongestionPricing(state.warehouse_map)
    costs = pricing.compute_position_costs([path])
    summary = pricing.summarize_congestion(costs)

    assert costs
    assert costs[(narrow_position.x, narrow_position.y)] > costs[(normal_position.x, normal_position.y)]
    assert "max_cost" in summary
    assert summary["top_hotspots"]
    assert summary["narrow_aisle_hotspot_count"] > 0
