"""Charging-request lifecycle metrics across runtime plan versions."""

from hmars.core.enums import RobotStatus
from hmars.core.models import (
    ChargingAction,
    Position,
    ReplanResult,
    RobotTaskSequence,
    SchedulePlan,
)
from hmars.simulation.charging_identity import charging_action_id
from hmars.simulation.schemas import RuntimeRobotState, SimulationFrame
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator


def _action(*, start: int = 10, end: int = 12) -> ChargingAction:
    return ChargingAction(
        planned_start_time=start,
        planned_end_time=end,
        battery_before=20,
        battery_after=40,
        charging_position=Position(x=1, y=1),
        charger_id="charger-1",
    )


def _plan(plan_id: str, actions: list[ChargingAction]) -> SchedulePlan:
    schedules = (
        [RobotTaskSequence(robot_id="robot-1", charging_actions=actions)]
        if actions
        else []
    )
    return SchedulePlan(
        plan_id=plan_id,
        strategy_name="test",
        assignments=[],
        robot_schedules=schedules,
    )


def _frame(time_step: int, outcomes: dict | None = None) -> SimulationFrame:
    metadata = (
        {"charging_action_outcomes": outcomes}
        if outcomes is not None
        else {}
    )
    return SimulationFrame(
        time_step=time_step,
        robot_states=[
            RuntimeRobotState(
                robot_id="robot-1",
                position=Position(x=1, y=1),
                battery=40,
                status=RobotStatus.IDLE,
                metadata=metadata,
            )
        ],
        task_states=[],
    )


def _applied_replan(
    initial: SchedulePlan,
    replacement: SchedulePlan,
    *,
    time_step: int,
) -> ReplanResult:
    return ReplanResult(
        replan_id=f"replan-{replacement.plan_id}",
        reason="validated runtime replacement",
        affected_tasks=[],
        old_plan_id=initial.plan_id,
        new_plan_id=replacement.plan_id,
        success=True,
        metadata={
            "execution_plan_applied": True,
            "time_step": time_step,
        },
        new_plan=replacement,
    )


def test_executed_requests_never_exceed_effective_adopted_requests() -> None:
    action = _action(start=0, end=1)
    plan = _plan("initial", [action])
    known_id = charging_action_id("robot-1", action)
    outcomes = {
        known_id: {"action_id": known_id, "status": "executed"},
        "orphan-action": {
            "action_id": "orphan-action",
            "status": "executed",
        },
    }

    energy = SimulationMetricsCalculator().calculate(
        [_frame(1, outcomes)],
        plan,
        [],
    )["energy_metrics"]

    assert energy["effective_charging_request_count"] == 1
    assert energy["executed_charging_action_count"] == 1
    assert energy["executed_charging_action_count"] <= energy[
        "effective_charging_request_count"
    ]
    assert energy["orphan_charging_outcome_count"] == 1
    assert energy["charging_request_conservation_ok"] is True


def test_applied_replacement_cancels_removed_future_action_not_unserved() -> None:
    initial_action = _action(start=10, end=12)
    initial = _plan("initial", [initial_action])
    replacement = _plan("replacement", [])
    replan = _applied_replan(initial, replacement, time_step=5)

    energy = SimulationMetricsCalculator().calculate(
        [_frame(0), _frame(15)],
        initial,
        [replan],
    )["energy_metrics"]

    assert energy["effective_charging_request_count"] == 1
    assert energy["cancelled_charging_request_count"] == 1
    assert energy["unserved_charging_request_count"] == 0
    assert energy["charging_request_conservation_ok"] is True
    record = energy["charging_request_lifecycle"][0]
    assert record["lifecycle_status"] == "cancelled"
    assert record["cancelled_by_plan_id"] == "replacement"


def test_action_inserted_by_applied_replan_enters_planned_and_adopted_counts() -> None:
    initial = _plan("initial", [])
    added_action = _action(start=5, end=7)
    replacement = _plan("replacement", [added_action])
    replan = _applied_replan(initial, replacement, time_step=2)
    action_id = charging_action_id("robot-1", added_action)

    energy = SimulationMetricsCalculator().calculate(
        [
            _frame(0),
            _frame(
                7,
                {
                    action_id: {
                        "action_id": action_id,
                        "status": "executed",
                    }
                },
            ),
        ],
        initial,
        [replan],
    )["energy_metrics"]

    assert energy["initial_planned_charging_request_count"] == 0
    assert energy["adopted_replan_charging_request_count"] == 1
    assert energy["planned_charging_action_count"] == 1
    assert energy["executed_charging_action_count"] == 1
    assert energy["unserved_charging_request_count"] == 0
    assert energy["duplicate_charging_action_declaration_count"] == 0


def test_duplicate_plan_charging_declarations_are_counted_explicitly() -> None:
    action = _action(start=0, end=1)
    plan = _plan("duplicate-declaration", [action, action.model_copy()])

    energy = SimulationMetricsCalculator().calculate(
        [_frame(0), _frame(1)],
        plan,
        [],
    )["energy_metrics"]

    assert energy["effective_charging_request_count"] == 1
    assert energy["duplicate_charging_action_declaration_count"] == 1
    assert energy["charging_request_conservation_ok"] is True


def test_failed_battery_replan_without_request_does_not_invent_unserved() -> None:
    initial = _plan("initial", [])
    failed = ReplanResult(
        replan_id="failed-battery-replan",
        reason="battery low and charging required",
        affected_tasks=[],
        old_plan_id=initial.plan_id,
        new_plan_id=None,
        success=False,
        explanation="energy recovery could not produce a valid plan",
        metadata={"time_step": 4},
    )

    energy = SimulationMetricsCalculator().calculate(
        [_frame(0), _frame(5)],
        initial,
        [failed],
    )["energy_metrics"]

    assert energy["effective_charging_request_count"] == 0
    assert energy["unserved_charging_request_count"] == 0
    assert energy["failed_charging_replan_count"] == 0
    assert energy["charging_request_conservation_ok"] is True


def test_failed_explicit_request_is_diagnostic_not_an_adopted_action() -> None:
    initial = _plan("initial", [])
    failed = ReplanResult(
        replan_id="failed-explicit-charge",
        reason="runtime proposal rejected",
        affected_tasks=[],
        old_plan_id=initial.plan_id,
        new_plan_id=None,
        success=False,
        metadata={
            "time_step": 4,
            "charging_request_id": "request-7",
        },
    )

    energy = SimulationMetricsCalculator().calculate(
        [_frame(5)],
        initial,
        [failed],
    )["energy_metrics"]

    assert energy["failed_charging_replan_count"] == 1
    assert energy["failed_explicit_charging_request_count"] == 1
    assert energy["effective_charging_request_count"] == 0
    assert energy["unserved_charging_request_count"] == 0
