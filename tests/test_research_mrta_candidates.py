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


def test_runtime_carried_task_stays_with_required_robot() -> None:
    robots = [
        Robot(
            robot_id="near",
            position=Position(x=0, y=0),
            battery=90,
            max_payload=20,
            status=RobotStatus.IDLE,
        ),
        Robot(
            robot_id="carrier",
            position=Position(x=6, y=0),
            battery=90,
            max_payload=20,
            status=RobotStatus.IDLE,
        ),
    ]
    wave = TaskWave(
        wave_id="runtime",
        tasks=[
            Task(
                task_id="carried",
                order_id="order-carried",
                pickup_location=Position(x=0, y=0),
                delivery_location=Position(x=7, y=0),
                required_payload=1,
                priority=5,
                deadline=50,
                metadata={
                    "pickup_already_completed": True,
                    "required_robot_id": "carrier",
                },
            )
        ],
        strategy="runtime_replan",
        created_time=10,
    )

    plans = TaskAllocator(
        TaskAllocationConfig(
            strategies=RESEARCH_STRATEGIES,
            current_time=10,
            enable_ortools=False,
        )
    ).allocate_waves([wave], robots)

    assert len(plans) == len(RESEARCH_STRATEGIES)
    for plan in plans:
        assert plan.assignments[0].robot_id == "carrier"
        assert plan.metrics["required_robot_assignment_count"] == 1
        assert plan.metrics["required_robot_constraint_satisfied_count"] == 1
        assert plan.metrics["required_robot_assignment_override_count"] == 0
        assert plan.metrics["required_robot_constraint_unassigned"] == []
        assert (
            plan.metrics["required_robot_constraint_enforcement"]
            == "pre_solver_feasible_pair_hard_constraint"
        )
        provenance = plan.metrics["strategy_provenance_by_wave"]["runtime"]
        assert provenance["requested_strategy"] in RESEARCH_STRATEGIES
        if provenance["requested_strategy"] == "ortools_cp_sat":
            assert provenance["actual_strategy"] == "auction_based"
            assert provenance["fallback_used"] is True
            assert provenance["solver_status"] == "DISABLED"


def _required_task(task_id: str, required_robot_id: str) -> Task:
    return Task(
        task_id=task_id,
        order_id=f"order-{task_id}",
        pickup_location=Position(x=0, y=0),
        delivery_location=Position(x=1, y=0),
        required_payload=1,
        priority=5,
        deadline=50,
        metadata={
            "pickup_already_completed": True,
            "required_robot_id": required_robot_id,
        },
    )


def _owner_robot(*, status: RobotStatus = RobotStatus.IDLE, battery: float = 90) -> Robot:
    return Robot(
        robot_id="owner",
        position=Position(x=2, y=0),
        battery=battery,
        max_payload=20,
        status=status,
    )


def _alternative_robot() -> Robot:
    return Robot(
        robot_id="alternative",
        position=Position(x=0, y=0),
        battery=95,
        max_payload=20,
        status=RobotStatus.IDLE,
    )


def test_required_robot_constraint_respects_multi_task_capacity_for_all_strategies() -> None:
    wave = TaskWave(
        wave_id="capacity",
        tasks=[_required_task("t1", "owner"), _required_task("t2", "owner")],
        strategy="runtime_replan",
        created_time=0,
    )
    plans = TaskAllocator(
        TaskAllocationConfig(
            strategies=RESEARCH_STRATEGIES,
            max_tasks_per_robot=1,
            enable_ortools=False,
        )
    ).allocate_wave(wave, [_alternative_robot(), _owner_robot()])

    for plan in plans:
        assert len(plan.assignments) == 1
        assert plan.assignments[0].robot_id == "owner"
        assert plan.metrics["unassigned_task_count"] == 1
        assert plan.metrics["required_robot_assignment_count"] == 2
        assert plan.metrics["required_robot_constraint_satisfied_count"] == 1
        assert plan.metrics["required_robot_assignment_override_count"] == 0
        assert len(plan.metrics["required_robot_constraint_unassigned"]) == 1
        assert (
            plan.metrics["required_robot_constraint_unassigned"][0]["reason_code"]
            == "required_robot_capacity_or_solver_unassigned"
        )


@pytest.mark.parametrize(
    ("robots", "required_robot_id", "reason_code"),
    [
        ([_alternative_robot()], "missing", "required_robot_not_present"),
        (
            [_alternative_robot(), _owner_robot(status=RobotStatus.FAULT)],
            "owner",
            "required_robot_infeasible",
        ),
        (
            [_alternative_robot(), _owner_robot(battery=5)],
            "owner",
            "required_robot_infeasible",
        ),
    ],
)
def test_required_robot_unavailable_or_infeasible_fails_closed_for_all_strategies(
    robots: list[Robot],
    required_robot_id: str,
    reason_code: str,
) -> None:
    wave = TaskWave(
        wave_id="fail-closed",
        tasks=[_required_task("carried", required_robot_id)],
        strategy="runtime_replan",
        created_time=0,
    )
    plans = TaskAllocator(
        TaskAllocationConfig(
            strategies=RESEARCH_STRATEGIES,
            enable_ortools=False,
        )
    ).allocate_wave(wave, robots)

    for plan in plans:
        assert plan.assignments == []
        assert plan.metrics["unassigned_task_count"] == 1
        assert plan.violations == ["unassigned_task:carried"]
        audit = plan.metrics["required_robot_constraint_unassigned"]
        assert len(audit) == 1
        assert audit[0]["reason_code"] == reason_code
        assert plan.metrics["required_robot_assignment_override_count"] == 0


def test_cp_sat_variable_domain_and_fallback_preserve_required_robot_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = [_required_task("t1", "owner"), _required_task("t2", "owner")]
    robots = [_alternative_robot(), _owner_robot()]
    allocator = ORToolsAllocator(max_tasks_per_robot=1)

    feasible_scores, score_records, hard_risk = allocator._feasible_pair_domain(
        tasks,
        robots,
    )
    assert set(feasible_scores) == {(1, 0), (1, 1)}
    assert set(score_records) == set(feasible_scores)
    assert set(hard_risk) == set(feasible_scores)

    for infeasible_owner in (
        _owner_robot(status=RobotStatus.FAULT),
        _owner_robot(battery=5),
    ):
        unavailable_domain = allocator._feasible_pair_domain(
            [tasks[0]],
            [_alternative_robot(), infeasible_owner],
        )
        assert unavailable_domain == ({}, {}, {})

    monkeypatch.setattr(ORToolsAllocator, "is_available", lambda self: False)
    fallback = allocator.allocate(tasks, robots)
    assert len(fallback.assignments) == 1
    assert fallback.assignments[0].robot_id == "owner"
    assert fallback.metrics["unassigned_task_count"] == 1
    assert fallback.metrics["requested_strategy"] == "ortools_cp_sat"
    assert fallback.metrics["actual_strategy"] == "auction_based"
    assert fallback.metrics["solver_status"] == "UNAVAILABLE"
    assert fallback.metrics["fallback_used"] is True
