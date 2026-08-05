"""Executable schedule/path fingerprint regression tests."""

from __future__ import annotations

from copy import deepcopy

import hmars.core.plan_fingerprints as fingerprint_module
from hmars.core.models import (
    BatteryPoint,
    ChargingAction,
    PathStep,
    Position,
    RobotPath,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    TerminalEgressPlan,
)
from hmars.core.plan_fingerprints import (
    PLAN_FINGERPRINT_SCHEMA_VERSION,
    build_execution_fingerprint,
    build_path_fingerprint,
    build_schedule_fingerprint,
    compare_execution_fingerprints,
    plan_fingerprint_layers,
    stamp_plan_fingerprints,
)


def _plan() -> SchedulePlan:
    return SchedulePlan(
        plan_id="volatile-id",
        strategy_name="test",
        assignments=[
            ScheduleAssignment(
                task_id="task",
                order_id="order",
                robot_id="robot",
                planned_start_time=1,
                planned_end_time=2,
                path=RobotPath(
                    robot_id="robot",
                    path=[
                        PathStep(t=1, position=Position(x=0, y=0)),
                        PathStep(t=2, position=Position(x=1, y=0)),
                    ],
                    distance=1,
                    estimated_time=1,
                ),
            )
        ],
    )


def _plan_with_robot_schedule() -> SchedulePlan:
    plan = _plan()
    plan.robot_schedules = [
        RobotTaskSequence(
            robot_id="robot",
            task_sequence=["task"],
            planned_start_time=1,
            planned_end_time=4,
            route=[
                PathStep(t=1, position=Position(x=0, y=0)),
                PathStep(t=2, position=Position(x=1, y=0)),
                PathStep(t=3, position=Position(x=2, y=0)),
            ],
            battery_curve=[
                BatteryPoint(time_step=1, battery=90.0),
                BatteryPoint(time_step=4, battery=84.0),
            ],
            charging_actions=[],
            terminal_egress=TerminalEgressPlan(
                egress_id="egress-runtime-label",
                robot_id="robot",
                after_task_id="task",
                planned_start_time=2,
                planned_end_time=4,
                path=RobotPath(
                    robot_id="robot",
                    path=[
                        PathStep(t=2, position=Position(x=1, y=0)),
                        PathStep(t=3, position=Position(x=2, y=0)),
                    ],
                    distance=1,
                    estimated_time=1,
                ),
                destination_id="parking-1",
                destination_position=Position(x=2, y=0),
            ),
        )
    ]
    return plan


def test_plan_id_does_not_change_executable_fingerprints() -> None:
    plan = _plan()
    renamed = deepcopy(plan)
    renamed.plan_id = "another-runtime-id"

    assert build_schedule_fingerprint(plan) == build_schedule_fingerprint(renamed)
    assert build_path_fingerprint(plan) == build_path_fingerprint(renamed)
    assert build_execution_fingerprint(plan) == build_execution_fingerprint(
        renamed
    )


def test_schedule_and_path_changes_have_separate_fingerprints() -> None:
    plan = _plan()
    retimed = deepcopy(plan)
    retimed.assignments[0].planned_end_time = 3
    rerouted = deepcopy(plan)
    rerouted.assignments[0].path.path[-1].position = Position(x=0, y=1)

    assert build_schedule_fingerprint(plan) != build_schedule_fingerprint(retimed)
    assert build_path_fingerprint(plan) == build_path_fingerprint(retimed)
    assert build_schedule_fingerprint(plan) == build_schedule_fingerprint(rerouted)
    assert build_path_fingerprint(plan) != build_path_fingerprint(rerouted)
    assert build_execution_fingerprint(plan) != build_execution_fingerprint(
        retimed
    )
    assert build_execution_fingerprint(plan) != build_execution_fingerprint(
        rerouted
    )


def test_stamp_keeps_assignment_fingerprint_and_adds_both_layers() -> None:
    plan = _plan()
    plan.metrics["assignment_fingerprint"] = "assignment-identity"

    stamped = stamp_plan_fingerprints(plan)

    assert stamped.metrics["assignment_fingerprint"] == "assignment-identity"
    assert len(stamped.metrics["schedule_fingerprint"]) == 64
    assert len(stamped.metrics["path_fingerprint"]) == 64
    assert len(stamped.metrics["execution_fingerprint"]) == 64
    assert stamped.metrics["plan_fingerprint"] == stamped.metrics[
        "execution_fingerprint"
    ]
    assert stamped.metrics["plan_fingerprint_schema_version"] == (
        PLAN_FINGERPRINT_SCHEMA_VERSION
    )
    assert plan_fingerprint_layers(stamped)["execution_fingerprint"] == (
        stamped.metrics["execution_fingerprint"]
    )


def test_malformed_plan_containers_fail_closed_without_a_hash() -> None:
    malformed = [
        {"assignments": "not-a-list"},
        {"assignments": [42]},
        {"assignments": [{"task_id": "t1", "robot_id": "r1", "path": "bad"}]},
        {"robot_schedules": [{"robot_id": "r1", "route": [42]}]},
        {"task_records": [{"task_id": "t1", "pickup": "bad"}]},
    ]

    for payload in malformed:
        assert build_schedule_fingerprint(payload) is None
        assert build_path_fingerprint(payload) is None
        assert build_execution_fingerprint(payload) is None


def test_execution_comparison_is_tri_state_and_missing_is_unverifiable() -> None:
    plan = _plan()
    renamed = deepcopy(plan)
    renamed.plan_id = "renamed-only"
    changed = deepcopy(plan)
    changed.assignments[0].planned_end_time = 3
    empty = SchedulePlan(
        plan_id="empty",
        strategy_name="test",
        assignments=[],
    )

    assert compare_execution_fingerprints(plan, renamed) == "equal"
    assert compare_execution_fingerprints(plan, changed) == "changed"
    assert compare_execution_fingerprints(empty, changed) == "unverifiable"


def test_execution_fingerprint_requires_both_authoritative_layers(
    monkeypatch,
) -> None:
    plan = _plan()
    monkeypatch.setattr(
        fingerprint_module,
        "build_schedule_fingerprint",
        lambda value: "schedule-layer",
    )
    monkeypatch.setattr(
        fingerprint_module,
        "build_path_fingerprint",
        lambda value: None,
    )

    layers = fingerprint_module.plan_fingerprint_layers(plan)

    assert layers["schedule_fingerprint"] == "schedule-layer"
    assert layers["path_fingerprint"] is None
    assert layers["execution_fingerprint"] is None

    monkeypatch.setattr(
        fingerprint_module,
        "build_schedule_fingerprint",
        lambda value: None,
    )
    monkeypatch.setattr(
        fingerprint_module,
        "build_path_fingerprint",
        lambda value: "path-layer",
    )

    layers = fingerprint_module.plan_fingerprint_layers(plan)

    assert layers["schedule_fingerprint"] is None
    assert layers["path_fingerprint"] == "path-layer"
    assert layers["execution_fingerprint"] is None


def test_derived_route_and_battery_forecast_do_not_manufacture_change() -> None:
    plan = _plan_with_robot_schedule()
    route_projection_changed = deepcopy(plan)
    route_projection_changed.robot_schedules[0].route[-1].position = Position(
        x=7,
        y=7,
    )
    battery_forecast_changed = deepcopy(plan)
    battery_forecast_changed.robot_schedules[0].battery_curve[-1].battery = 12.0

    assert build_path_fingerprint(plan) == build_path_fingerprint(
        route_projection_changed
    )
    assert build_schedule_fingerprint(plan) == build_schedule_fingerprint(
        battery_forecast_changed
    )
    assert compare_execution_fingerprints(
        plan,
        route_projection_changed,
    ) == "equal"
    assert compare_execution_fingerprints(
        plan,
        battery_forecast_changed,
    ) == "equal"


def test_authoritative_execution_fields_each_change_fingerprint() -> None:
    plan = _plan_with_robot_schedule()

    assignment_path_changed = deepcopy(plan)
    assignment_path_changed.assignments[0].path.path[-1].position = Position(
        x=0,
        y=1,
    )

    task_sequence_changed = deepcopy(plan)
    task_sequence_changed.robot_schedules[0].task_sequence.append("task-2")

    charging_action_changed = deepcopy(plan)
    charging_action_changed.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=4,
            planned_end_time=6,
            battery_before=84.0,
            battery_after=96.0,
            charging_position=Position(x=3, y=0),
            reason="reserve restoration",
        )
    )

    egress_path_changed = deepcopy(plan)
    egress_path_changed.robot_schedules[
        0
    ].terminal_egress.path.path[-1].position = Position(x=2, y=1)

    egress_timing_changed = deepcopy(plan)
    egress_timing_changed.robot_schedules[
        0
    ].terminal_egress.planned_end_time = 5

    for changed in (
        assignment_path_changed,
        task_sequence_changed,
        charging_action_changed,
        egress_path_changed,
        egress_timing_changed,
    ):
        assert compare_execution_fingerprints(plan, changed) == "changed"


def test_charge_anchor_changes_semantics_without_changing_legacy_hash() -> None:
    legacy = _plan_with_robot_schedule()
    legacy.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=4,
            planned_end_time=6,
            battery_before=84.0,
            battery_after=96.0,
            charging_position=Position(x=3, y=0),
            reason="reserve restoration",
        )
    )
    legacy_payload_with_null = legacy.model_dump(mode="json")
    legacy_payload_without_field = deepcopy(legacy_payload_with_null)
    legacy_payload_without_field["robot_schedules"][0]["charging_actions"][
        0
    ].pop("anchor_task_id")

    expected_legacy_hash = (
        "ed9a1dd3d32f42c420af3852d8b91a0ac8a16845089adbeb27693fd5f6a91d96"
    )
    assert build_schedule_fingerprint(legacy) == expected_legacy_hash
    assert (
        build_schedule_fingerprint(legacy_payload_with_null)
        == expected_legacy_hash
    )
    assert (
        build_schedule_fingerprint(legacy_payload_without_field)
        == expected_legacy_hash
    )

    anchor_a = deepcopy(legacy)
    anchor_a.robot_schedules[0].charging_actions[0].anchor_task_id = "task"
    anchor_b = deepcopy(legacy)
    anchor_b.robot_schedules[0].charging_actions[0].anchor_task_id = "task-2"

    assert build_schedule_fingerprint(anchor_a) != expected_legacy_hash
    assert build_schedule_fingerprint(anchor_b) != expected_legacy_hash
    assert build_schedule_fingerprint(anchor_a) != build_schedule_fingerprint(
        anchor_b
    )


def test_physical_charger_changes_semantics_without_changing_legacy_hash() -> None:
    legacy = _plan_with_robot_schedule()
    legacy.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=4,
            planned_end_time=6,
            battery_before=84.0,
            battery_after=96.0,
            charging_position=Position(x=3, y=0),
            reason="reserve restoration",
        )
    )
    payload_with_null = legacy.model_dump(mode="json")
    payload_without_field = deepcopy(payload_with_null)
    payload_without_field["robot_schedules"][0]["charging_actions"][0].pop(
        "charger_id"
    )

    expected_legacy_hash = (
        "ed9a1dd3d32f42c420af3852d8b91a0ac8a16845089adbeb27693fd5f6a91d96"
    )
    assert build_schedule_fingerprint(legacy) == expected_legacy_hash
    assert build_schedule_fingerprint(payload_with_null) == expected_legacy_hash
    assert build_schedule_fingerprint(payload_without_field) == expected_legacy_hash

    charger_a = deepcopy(legacy)
    charger_a.robot_schedules[0].charging_actions[0].charger_id = "charger-a"
    charger_b = deepcopy(legacy)
    charger_b.robot_schedules[0].charging_actions[0].charger_id = "charger-b"

    assert build_schedule_fingerprint(charger_a) != expected_legacy_hash
    assert build_schedule_fingerprint(charger_b) != expected_legacy_hash
    assert build_schedule_fingerprint(charger_a) != build_schedule_fingerprint(
        charger_b
    )


def test_invalid_external_charge_anchor_fails_fingerprint_validation() -> None:
    plan = _plan_with_robot_schedule()
    plan.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=4,
            planned_end_time=6,
            battery_before=84.0,
            battery_after=96.0,
            charging_position=Position(x=3, y=0),
        )
    )
    payload = plan.model_dump(mode="json")

    for invalid_anchor in ("", 42):
        malformed = deepcopy(payload)
        malformed["robot_schedules"][0]["charging_actions"][0][
            "anchor_task_id"
        ] = invalid_anchor
        assert build_schedule_fingerprint(malformed) is None


def test_invalid_external_charger_identity_fails_fingerprint_validation() -> None:
    plan = _plan_with_robot_schedule()
    plan.robot_schedules[0].charging_actions.append(
        ChargingAction(
            planned_start_time=4,
            planned_end_time=6,
            battery_before=84.0,
            battery_after=96.0,
            charging_position=Position(x=3, y=0),
        )
    )
    payload = plan.model_dump(mode="json")

    for invalid_charger_id in ("", 42):
        malformed = deepcopy(payload)
        malformed["robot_schedules"][0]["charging_actions"][0][
            "charger_id"
        ] = invalid_charger_id
        assert build_schedule_fingerprint(malformed) is None
