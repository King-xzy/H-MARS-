"""Tests for auction-based MRTA allocation."""

from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_auction_generate_bids_and_allocate_constraints() -> None:
    """Auction allocation should respect one task and one robot constraints."""

    state = WarehouseRepository("data/sample").load_state()
    waves = WESService(current_time=0).run(state)["waves"]
    wave = waves[0]
    allocator = AuctionAllocator(current_time=0, max_tasks_per_robot=1)

    bids = allocator.generate_bids(wave.tasks, state.robots)
    plan = allocator.allocate(wave.tasks, state.robots)

    assert bids
    assert plan.strategy_name == "auction_based"
    task_ids = [assignment.task_id for assignment in plan.assignments]
    robot_ids = [assignment.robot_id for assignment in plan.assignments]
    assert len(task_ids) == len(set(task_ids))
    assert len(robot_ids) == len(set(robot_ids))
    assert "assigned_task_count" in plan.metrics
    assert "unassigned_task_count" in plan.metrics
    assert all(assignment.reason for assignment in plan.assignments)
