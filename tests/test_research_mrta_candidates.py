"""Research-contract tests for diverse and truthfully labelled MRTA candidates."""

from __future__ import annotations

import pytest

from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.algorithms.ortools_allocator import ORToolsAllocator
from hmars.algorithms.task_allocator import TaskAllocationConfig, TaskAllocator
from hmars.core.enums import RobotStatus
from hmars.core.models import Position, Robot, Task, TaskWave
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


RESEARCH_STRATEGIES = [
    "nearest_greedy",
    "auction_based",
    "ortools_cp_sat",
    "game_balanced",
    "deadline_aware",
    "energy_reserve",
    "minmax_load",
    "local_search_repair",
]


def test_research_candidate_set_records_actual_strategy_and_fingerprint() -> None:
    state = WarehouseRepository("data/sample").load_state()
    waves = WESService(current_time=0).run(state)["waves"]

    plans = TaskAllocator(
        TaskAllocationConfig(strategies=RESEARCH_STRATEGIES)
    ).allocate_waves(waves, state.robots, state.warehouse_map)

    assert len(plans) == len(RESEARCH_STRATEGIES)
    assert {plan.metrics["requested_strategy"] for plan in plans} == set(
        RESEARCH_STRATEGIES
    )
    assert all(len(plan.metrics["assignment_fingerprint"]) == 64 for plan in plans)
    # A CP-SAT fallback may duplicate auction, but the remaining deterministic
    # strategies must still create a materially diverse candidate set.
    assert len({plan.metrics["assignment_fingerprint"] for plan in plans}) >= 6

    cp_plan = next(
        plan for plan in plans if plan.metrics["requested_strategy"] == "ortools_cp_sat"
    )
    if cp_plan.metrics["fallback_used"]:
        assert cp_plan.strategy_name != "ortools_cp_sat"
        assert cp_plan.metrics["actual_strategy"] == "auction_based"
        assert cp_plan.metrics["fallback_reason"]


def test_cp_sat_strict_mode_fails_fast_when_solver_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ORToolsAllocator, "is_available", lambda self: False)
    allocator = ORToolsAllocator(strict_solver=True)

    with pytest.raises(RuntimeError, match="strict mode"):
        allocator.allocate([], [])


def test_low_battery_threshold_reaches_auction_and_cp_sat_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=27,
        max_payload=20,
        status=RobotStatus.IDLE,
    )
    task = Task(
        task_id="t1",
        order_id="o1",
        pickup_location=Position(x=2, y=0),
        delivery_location=Position(x=4, y=0),
        required_payload=1,
        priority=5,
        deadline=50,
    )

    permissive = AuctionAllocator(
        low_battery_threshold=25
    ).allocate([task], [robot])
    conservative = AuctionAllocator(
        low_battery_threshold=30
    ).allocate([task], [robot])
    assert permissive.assignments[0].score > conservative.assignments[0].score

    monkeypatch.setattr(ORToolsAllocator, "is_available", lambda self: False)
    fallback = ORToolsAllocator(
        low_battery_threshold=30
    ).allocate([task], [robot])
    assert fallback.assignments[0].score == conservative.assignments[0].score
    assert fallback.metrics["fallback_used"] is True


def test_all_old_task_allocator_strategies_receive_low_battery_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ORToolsAllocator, "is_available", lambda self: False)
    wave = TaskWave(
        wave_id="w1",
        tasks=[
            Task(
                task_id="t1",
                order_id="o1",
                pickup_location=Position(x=2, y=0),
                delivery_location=Position(x=4, y=0),
                required_payload=1,
                priority=5,
                deadline=50,
            )
        ],
        strategy="test",
        created_time=0,
    )
    robot = Robot(
        robot_id="r1",
        position=Position(x=0, y=0),
        battery=27,
        max_payload=20,
        status=RobotStatus.IDLE,
    )
    low = TaskAllocator(
        TaskAllocationConfig(
            strategies=[
                "nearest_greedy",
                "auction_based",
                "ortools_cp_sat",
                "game_balanced",
            ],
            low_battery_threshold=25,
        )
    ).allocate_wave(wave, [robot])
    high = TaskAllocator(
        TaskAllocationConfig(
            strategies=[
                "nearest_greedy",
                "auction_based",
                "ortools_cp_sat",
                "game_balanced",
            ],
            low_battery_threshold=30,
        )
    ).allocate_wave(wave, [robot])

    assert [plan.assignments[0].score for plan in low] != [
        plan.assignments[0].score for plan in high
    ]
    assert all(
        low_plan.assignments[0].score > high_plan.assignments[0].score
        for low_plan, high_plan in zip(low, high)
    )

