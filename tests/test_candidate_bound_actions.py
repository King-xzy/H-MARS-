"""Tests for deterministic actions grounded on the Judge candidate."""

from __future__ import annotations

from copy import deepcopy

import pytest

from hmars.core.enums import RobotStatus
from hmars.core.models import (
    GlobalTaskRecord,
    Position,
    Robot,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
)
from hmars.agents.candidate_evaluation import (
    candidate_plan_evidence_fingerprint,
    evaluate_candidate_plans,
)
from hmars.orchestration.candidate_bound_actions import build_candidate_bound_actions


def _task(
    task_id: str,
    deadline: int,
    *,
    payload: float = 1.0,
    required_robot_id: str | None = None,
) -> Task:
    metadata = {}
    if required_robot_id:
        metadata["required_robot_id"] = required_robot_id
    return Task(
        task_id=task_id,
        order_id=f"o_{task_id}",
        pickup_location=Position(x=1, y=0),
        delivery_location=Position(x=2, y=0),
        required_payload=payload,
        priority=3,
        deadline=deadline,
        metadata=metadata,
    )


def _robots(
    *,
    target_status: RobotStatus = RobotStatus.IDLE,
    target_payload: float = 20.0,
    target_battery: float = 90.0,
) -> list[Robot]:
    return [
        Robot(
            robot_id="r1",
            position=Position(x=0, y=0),
            battery=90,
            max_payload=20,
            status=RobotStatus.IDLE,
        ),
        Robot(
            robot_id="r2",
            position=Position(x=5, y=0),
            battery=target_battery,
            max_payload=target_payload,
            status=target_status,
        ),
    ]


def _plan(
    task_ids: tuple[str, ...] = ("t1", "t2", "t3"),
    *,
    deadline_score: float = 0.55,
    load_score: float = 0.70,
) -> SchedulePlan:
    assignments = []
    start = 0
    for task_id in task_ids:
        assignments.append(
            ScheduleAssignment(
                task_id=task_id,
                order_id=f"o_{task_id}",
                robot_id="r1",
                planned_start_time=start,
                planned_end_time=start + 10,
            )
        )
        start += 10
    return SchedulePlan(
        plan_id="judge_candidate",
        strategy_name="ortools_cp_sat",
        assignments=assignments,
        metrics={
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
            "canonical_score": 0.80,
            "game_total_score": 0.80,
            "deadline_satisfaction_score": deadline_score,
            "game_deadline_satisfaction_score": deadline_score,
            "load_balance_score": load_score,
            "game_load_balance_score": load_score,
            "assigned_task_count": len(assignments),
            "unassigned_task_count": 0,
            "robot_count": 2,
            "active_robot_count": 1,
            "assignment_distribution": {"r1": len(assignments), "r2": 0},
        },
    )


def _opinion(
    agent_name: str,
    selected_plan_id: str = "specialist_candidate",
    *,
    include_evaluation: bool = True,
    position: str = "suggest",
    target_risk: str | None = None,
    target_plan: SchedulePlan | None = None,
    task_inputs: list[Task] | None = None,
) -> dict:
    objective = (
        "deadline" if agent_name == "OrderPriorityAgent" else "load_balance"
    )
    source_plan = target_plan or _plan()
    if target_risk == "low":
        source_plan = source_plan.model_copy(
            deep=True,
            update={
                "metrics": {
                    **source_plan.metrics,
                    (
                        "deadline_satisfaction_score"
                        if objective == "deadline"
                        else "load_balance_score"
                    ): 0.95,
                    (
                        "game_deadline_satisfaction_score"
                        if objective == "deadline"
                        else "game_load_balance_score"
                    ): 0.95,
                }
            },
        )
    selected_plan = source_plan.model_copy(
        deep=True,
        update={
            "plan_id": selected_plan_id,
            "metrics": {
                **source_plan.metrics,
                (
                    "deadline_satisfaction_score"
                    if objective == "deadline"
                    else "load_balance_score"
                ): 0.90,
                (
                    "game_deadline_satisfaction_score"
                    if objective == "deadline"
                    else "game_load_balance_score"
                ): 0.90,
            },
        },
    )
    evidence_tasks = task_inputs
    if evidence_tasks is None and source_plan.task_records:
        evidence_tasks = [
            _task(record.task_id, record.deadline)
            for record in source_plan.task_records
        ]
    evaluations = (
        [
            evaluate_candidate_plans(
                [source_plan.model_dump(mode="json")],
                objective,
                tasks=evidence_tasks,
            )[0],
            evaluate_candidate_plans(
                [selected_plan.model_dump(mode="json")],
                objective,
                tasks=evidence_tasks,
            )[0],
        ]
        if include_evaluation
        else []
    )
    return {
        "opinion_id": f"op_{agent_name}",
        "agent_name": agent_name,
        "round_id": 0,
        "plan_id": selected_plan_id,
        "position": position,
        "confidence": 0.83,
        "metadata": {
            "selected_plan_id": selected_plan_id,
            "candidate_evaluations": evaluations,
            "llm_source": "real_api",
        },
    }


def _global_plan() -> SchedulePlan:
    plan = _plan()
    records = [
        GlobalTaskRecord(
            task_id=task_id,
            order_id=f"o_{task_id}",
            wave_id="wave_1",
            pickup=Position(x=1, y=0),
            delivery=Position(x=2, y=0),
            deadline=deadline,
            assigned_robot="r1",
            planned_start_time=index * 10,
            planned_end_time=index * 10 + 10,
        )
        for index, (task_id, deadline) in enumerate(
            (("t1", 100), ("t2", 8), ("t3", 100))
        )
    ]
    assignments = [
        item.model_copy(update={"wave_id": "wave_1"})
        for item in plan.assignments
    ]
    return plan.model_copy(
        deep=True,
        update={
            "plan_scope": "global",
            "wave_ids": ["wave_1"],
            "assignments": assignments,
            "task_records": records,
        },
    )


def _fingerprint_payload() -> dict:
    return {
        "plan_id": "candidate-A",
        "plan_version": "candidate_v0",
        "strategy_name": "ortools_cp_sat",
        "plan_scope": "global",
        "wave_ids": ["wave_1"],
        "assignments": [
            {
                "task_id": "t1",
                "order_id": "o_t1",
                "wave_id": "wave_1",
                "robot_id": "r1",
                "planned_start_time": 0,
                "planned_end_time": 10,
                "status": "assigned",
                "path": {
                    "robot_id": "r1",
                    "path": [
                        {"t": 0, "position": {"x": 0, "y": 0}},
                        {"t": 1, "position": {"x": 1, "y": 0}},
                    ],
                    "distance": 1,
                    "estimated_time": 1,
                },
            }
        ],
        "task_records": [
            {
                "task_id": "t1",
                "order_id": "o_t1",
                "wave_id": "wave_1",
                "pickup": {"x": 1, "y": 0},
                "delivery": {"x": 2, "y": 0},
                "deadline": 20,
                "release_time": 0,
                "assigned_robot": "r1",
                "status": "assigned",
                "planned_start_time": 0,
                "planned_end_time": 10,
            }
        ],
        "robot_schedules": [
            {
                "robot_id": "r1",
                "task_sequence": ["t1"],
                "planned_start_time": 0,
                "planned_end_time": 12,
                "battery_curve": [
                    {"time_step": 0, "battery": 90, "source": "predicted"},
                    {"time_step": 10, "battery": 84, "source": "predicted"},
                ],
                "charging_actions": [],
                "route": [
                    {"t": 0, "position": {"x": 0, "y": 0}},
                    {"t": 1, "position": {"x": 1, "y": 0}},
                ],
                "terminal_egress": {
                    "egress_id": "egress-r1",
                    "robot_id": "r1",
                    "after_task_id": "t1",
                    "planned_start_time": 10,
                    "planned_end_time": 12,
                    "path": [
                        {"t": 10, "position": {"x": 2, "y": 0}},
                        {"t": 12, "position": {"x": 3, "y": 0}},
                    ],
                    "destination_type": "parking_bay",
                    "destination_id": "parking-1",
                    "destination_position": {"x": 3, "y": 0},
                    "expected_movement_edges": 1,
                    "expected_energy_consumption": 1.0,
                },
            }
        ],
        "metrics": {
            "mapf_priority_overrides": {"r1": 3},
            "hard_constraint_feasible": True,
            "hard_violation_count": 0,
        },
    }


def test_deadline_swap_is_bound_to_judge_plan_and_strictly_improves() -> None:
    tasks = [_task("t1", 100), _task("t2", 8), _task("t3", 100)]

    result = build_candidate_bound_actions(
        _plan(),
        tasks,
        _robots(),
        [_opinion("OrderPriorityAgent", "deadline_agents_choice")],
        enabled_roles=["order_priority"],
    )

    assert len(result.actions) == 1
    action = result.actions[0]
    assert action.action_type == "SWAP_TASK_ORDER"
    assert action.target_plan_id == "judge_candidate"
    assert (action.task_id, action.other_task_id, action.robot_id) == ("t1", "t2", "r1")
    assert action.evidence["source_selected_plan_id"] == "deadline_agents_choice"
    assert action.evidence["judge_selected_plan_id"] == "judge_candidate"
    assert action.evidence["regrounded_to_judge_candidate"] is True
    assert action.evidence["screening_proxy_only"] is True
    assert action.evidence["debate_provenance"]["source_agent_role"] == (
        "order_priority"
    )
    assert action.evidence["objective_after"]["total_lateness"] < action.evidence["objective_before"]["total_lateness"]
    assert (
        action.evidence["objective_after"]["screening_deadline_satisfaction"]
        > action.evidence["objective_before"]["screening_deadline_satisfaction"]
    )
    assert action.evidence["llm_authored"] is False
    assert action.evidence["proposal_origin"] == (
        "post_judge_candidate_bound_builder"
    )
    assert action.evidence["source_agent_llm_source"] == "real_api"
    assert action.evidence["source_candidate_evaluation_hash"]


def test_deadline_swap_fails_closed_when_no_strict_improvement_exists() -> None:
    tasks = [_task("t1", 100), _task("t2", 100), _task("t3", 100)]

    result = build_candidate_bound_actions(
        _plan(),
        tasks,
        _robots(),
        [_opinion("OrderPriorityAgent")],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == "no_valid_strict_deadline_improvement"
    assert {item["reason"] for item in result.rejections} == {
        "deadline_objective_not_strictly_improved"
    }


def test_load_reassignment_strictly_improves_max_range_and_variance() -> None:
    tasks = [_task("t1", 100), _task("t2", 100), _task("t3", 100)]

    result = build_candidate_bound_actions(
        _plan(),
        tasks,
        _robots(),
        [_opinion("RobotResourceAgent", "load_agents_choice")],
        enabled_roles=["robot_resource"],
    )

    assert len(result.actions) == 1
    action = result.actions[0]
    assert action.action_type == "REASSIGN_TASK"
    assert action.target_plan_id == "judge_candidate"
    assert (action.task_id, action.from_robot_id, action.to_robot_id) == ("t1", "r1", "r2")
    before = action.evidence["objective_before"]
    after = action.evidence["objective_after"]
    assert (after["max_load"], after["load_range"], after["load_variance"]) < (
        before["max_load"], before["load_range"], before["load_variance"]
    )
    assert after["load_balance_score"] > before["load_balance_score"]
    assert action.evidence["debate_provenance"]["source_agent_role"] == (
        "robot_resource"
    )
    assert action.evidence["target_assignment_screening"]["feasible"] is True


@pytest.mark.parametrize(
    ("task_kwargs", "robot_kwargs", "reason_fragment"),
    [
        ({"required_robot_id": "r1"}, {}, "required_robot_id hard constraint"),
        ({}, {"target_status": RobotStatus.FAULT}, "FAULT"),
        ({"payload": 10.0}, {"target_payload": 5.0}, "payload insufficient"),
        ({}, {"target_battery": 5.0}, "critically low"),
    ],
)
def test_load_reassignment_reuses_feasibility_validator(
    task_kwargs: dict, robot_kwargs: dict, reason_fragment: str
) -> None:
    tasks = [
        _task("t1", 100, **task_kwargs),
        _task("t2", 100, **task_kwargs),
        _task("t3", 100, **task_kwargs),
    ]

    result = build_candidate_bound_actions(
        _plan(),
        tasks,
        _robots(**robot_kwargs),
        [_opinion("RobotResourceAgent")],
        enabled_roles=["robot_resource"],
    )

    assert result.actions == []
    robot_diagnostic = next(
        item for item in result.diagnostics if item["agent"] == "RobotResourceAgent"
    )
    assert robot_diagnostic["reason"] == "no_feasible_strict_load_improvement"
    assert all("validator_rejected:" in item["reason"] for item in result.rejections)
    assert any(reason_fragment in item["reason"] for item in result.rejections)


def test_load_reassignment_fails_closed_when_robot_context_is_missing() -> None:
    plan = _plan().model_copy(
        update={
            "robot_schedules": [
                RobotTaskSequence(
                    robot_id="r1", task_sequence=["t1", "t2", "t3"]
                ),
                RobotTaskSequence(robot_id="r2", task_sequence=[]),
            ]
        }
    )

    result = build_candidate_bound_actions(
        plan,
        [_task("t1", 100), _task("t2", 100), _task("t3", 100)],
        [_robots()[0]],
        [_opinion("RobotResourceAgent", target_plan=plan)],
        enabled_roles=["robot_resource"],
    )

    assert result.actions == []
    robot_diagnostic = next(
        item for item in result.diagnostics if item["agent"] == "RobotResourceAgent"
    )
    assert robot_diagnostic["reason"] == (
        "no_feasible_strict_load_improvement"
    )
    assert {item["reason"] for item in result.rejections} == {
        "target_robot_evidence_missing"
    }


@pytest.mark.parametrize(
    ("tamper", "integrity_reason"),
    [
        (
            lambda row: row.update({"candidate_identity_hash": "0" * 64}),
            "selected_candidate_identity_hash_invalid",
        ),
        (
            lambda row: row.update({"objective_score": 0.99}),
            "selected_candidate_metric_snapshot_row_mismatch",
        ),
    ],
)
def test_load_gap_rejects_unbound_selected_candidate_evaluation(
    tamper, integrity_reason: str
) -> None:
    plan = _plan(load_score=0.80)
    opinion = _opinion("RobotResourceAgent", target_plan=plan)
    tamper(opinion["metadata"]["candidate_evaluations"][1])

    result = build_candidate_bound_actions(
        plan,
        [_task("t1", 100), _task("t2", 100), _task("t3", 100)],
        _robots(),
        [opinion],
        enabled_roles=["robot_resource"],
    )

    assert result.actions == []
    diagnostic = next(
        item for item in result.diagnostics if item["agent"] == "RobotResourceAgent"
    )
    assert diagnostic["reason"] == "specialist_risk_not_observed"
    assert diagnostic["risk_predicate"][
        "source_selected_evaluation_integrity"
    ]["reason"] == integrity_reason


def test_load_gap_accepts_integrity_bound_selected_candidate_evaluation() -> None:
    plan = _plan(load_score=0.80)

    result = build_candidate_bound_actions(
        plan,
        [_task("t1", 100), _task("t2", 100), _task("t3", 100)],
        _robots(),
        [_opinion("RobotResourceAgent", target_plan=plan)],
        enabled_roles=["robot_resource"],
    )

    assert len(result.actions) == 1
    assert result.actions[0].evidence["risk_predicate"][
        "source_selected_evaluation_integrity"
    ]["valid"] is True


def test_enabled_role_and_opinion_gates_fail_closed() -> None:
    tasks = [_task("t1", 100), _task("t2", 8), _task("t3", 100)]

    disabled = build_candidate_bound_actions(
        _plan(), tasks, _robots(), [_opinion("OrderPriorityAgent")], enabled_roles=[]
    )
    missing = build_candidate_bound_actions(
        _plan(), tasks, _robots(), [], enabled_roles=["order_priority"]
    )

    assert disabled.actions == []
    assert {item["reason"] for item in disabled.diagnostics} == {"agent_role_disabled"}
    assert missing.actions == []
    assert any(item["reason"] == "source_opinion_missing" for item in missing.diagnostics)


@pytest.mark.parametrize(
    ("opinion", "reason"),
    [
        (
            _opinion("OrderPriorityAgent", include_evaluation=False),
            "judge_candidate_evaluation_missing",
        ),
        (
            _opinion(
                "OrderPriorityAgent",
                position="oppose",
            ),
            "source_opinion_does_not_support_optimization",
        ),
        (
            _opinion(
                "OrderPriorityAgent",
                target_risk="low",
            ),
            "specialist_risk_not_observed",
        ),
    ],
)
def test_specialist_evidence_gate_rejects_unattributable_actions(
    opinion: dict, reason: str
) -> None:
    current_plan = (
        _plan(deadline_score=0.95)
        if reason == "specialist_risk_not_observed"
        else _plan()
    )
    result = build_candidate_bound_actions(
        current_plan,
        [_task("t1", 100), _task("t2", 8), _task("t3", 100)],
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )
    assert result.actions == []
    assert result.diagnostics[0]["reason"] == reason


def test_specialist_evidence_gate_rejects_stale_same_id_candidate() -> None:
    plan = _plan()
    opinion = _opinion("OrderPriorityAgent", target_plan=plan)
    opinion["metadata"]["candidate_evaluations"][0][
        "candidate_fingerprint"
    ] = "0" * 64

    result = build_candidate_bound_actions(
        plan,
        [_task("t1", 100), _task("t2", 8), _task("t3", 100)],
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == (
        "judge_candidate_evaluation_fingerprint_mismatch"
    )


def test_deadline_and_load_actions_do_not_target_the_same_task() -> None:
    tasks = [_task("t1", 100), _task("t2", 8), _task("t3", 100)]

    result = build_candidate_bound_actions(
        _plan(),
        tasks,
        _robots(),
        [_opinion("OrderPriorityAgent"), _opinion("RobotResourceAgent")],
        enabled_roles=["order_priority", "robot_resource"],
    )

    assert [item.action_type for item in result.actions] == [
        "SWAP_TASK_ORDER",
        "REASSIGN_TASK",
    ]
    deadline_tasks = {result.actions[0].task_id, result.actions[0].other_task_id}
    assert result.actions[1].task_id not in deadline_tasks
    assert result.actions[1].task_id == "t3"
    assert any(
        item["reason"] == "task_reserved_by_prior_candidate_bound_action"
        for item in result.rejections
    )


def test_load_action_fails_closed_when_deadline_action_reserves_all_tasks() -> None:
    tasks = [_task("t1", 100), _task("t2", 8)]
    plan = _plan(("t1", "t2"))

    result = build_candidate_bound_actions(
        plan,
        tasks,
        _robots(),
        [
            _opinion("OrderPriorityAgent", target_plan=plan),
            _opinion("RobotResourceAgent", target_plan=plan),
        ],
        enabled_roles=["order_priority", "robot_resource"],
    )

    assert [item.action_type for item in result.actions] == ["SWAP_TASK_ORDER"]
    robot_diagnostic = next(
        item for item in result.diagnostics if item["agent"] == "RobotResourceAgent"
    )
    assert robot_diagnostic["reason"] == "no_feasible_strict_load_improvement"
    assert all(
        item["reason"] == "task_reserved_by_prior_candidate_bound_action"
        for item in result.rejections
        if item["agent"] == "RobotResourceAgent"
    )


@pytest.mark.parametrize(
    ("mutator", "semantic_layer"),
    [
        (
            lambda payload: payload["assignments"][0].update(
                {"wave_id": "wave_2"}
            ),
            "assignment_wave",
        ),
        (
            lambda payload: payload["task_records"][0].update(
                {"deadline": 21}
            ),
            "task_record",
        ),
        (
            lambda payload: payload["robot_schedules"][0][
                "terminal_egress"
            ]["destination_position"].update({"x": 4}),
            "terminal_egress",
        ),
        (
            lambda payload: payload["metrics"][
                "mapf_priority_overrides"
            ].update({"r1": 4}),
            "mapf_priority_override",
        ),
    ],
)
def test_candidate_fingerprint_covers_executable_semantics(
    mutator, semantic_layer: str
) -> None:
    baseline = _fingerprint_payload()
    changed = deepcopy(baseline)
    mutator(changed)

    assert candidate_plan_evidence_fingerprint(baseline)
    assert candidate_plan_evidence_fingerprint(changed) != (
        candidate_plan_evidence_fingerprint(baseline)
    ), semantic_layer


def test_candidate_fingerprint_ignores_derived_battery_curve() -> None:
    baseline = _fingerprint_payload()
    changed = deepcopy(baseline)
    changed["robot_schedules"][0]["battery_curve"][1]["battery"] = 12

    assert candidate_plan_evidence_fingerprint(changed) == (
        candidate_plan_evidence_fingerprint(baseline)
    )


def test_candidate_fingerprint_keeps_identity_and_version_separate() -> None:
    baseline = _fingerprint_payload()
    relabeled = deepcopy(baseline)
    relabeled["plan_id"] = "candidate-B"
    relabeled["plan_version"] = "optimization_round_9"

    assert candidate_plan_evidence_fingerprint(relabeled) == (
        candidate_plan_evidence_fingerprint(baseline)
    )


def test_specialist_evidence_gate_rejects_stale_plan_version() -> None:
    evidence_plan = _plan()
    evidence_plan.metrics["plan_version"] = "candidate_v0"
    opinion = _opinion("OrderPriorityAgent", target_plan=evidence_plan)
    current_plan = evidence_plan.model_copy(deep=True)
    current_plan.metrics["plan_version"] = "optimization_round_1"

    result = build_candidate_bound_actions(
        current_plan,
        [_task("t1", 100), _task("t2", 8), _task("t3", 100)],
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == (
        "judge_candidate_evaluation_plan_version_mismatch"
    )


def test_specialist_evidence_gate_rejects_stale_metric_snapshot() -> None:
    evidence_plan = _plan(deadline_score=0.55)
    opinion = _opinion("OrderPriorityAgent", target_plan=evidence_plan)
    current_plan = evidence_plan.model_copy(
        deep=True,
        update={
            "metrics": {
                **evidence_plan.metrics,
                "deadline_satisfaction_score": 0.95,
                "game_deadline_satisfaction_score": 0.95,
            }
        },
    )

    result = build_candidate_bound_actions(
        current_plan,
        [_task("t1", 100), _task("t2", 8), _task("t3", 100)],
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == (
        "judge_candidate_metric_snapshot_mismatch"
    )


def test_specialist_evidence_gate_rejects_stale_task_evidence() -> None:
    plan = _global_plan()
    opinion = _opinion("OrderPriorityAgent", target_plan=plan)
    current_tasks = [
        _task("t1", 100),
        _task("t2", 9),
        _task("t3", 100),
    ]

    result = build_candidate_bound_actions(
        plan,
        current_tasks,
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == (
        "judge_candidate_task_evidence_mismatch"
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda task: setattr(task, "required_payload", 7.5),
        lambda task: setattr(task, "priority", 5),
        lambda task: task.metadata.update({"fragile": True}),
        lambda task: task.metadata.update({"service_class": "cold_chain"}),
    ],
)
def test_specialist_evidence_gate_rejects_changed_task_semantics(
    mutate,
) -> None:
    plan = _global_plan()
    original_tasks = [
        _task("t1", 100),
        _task("t2", 8),
        _task("t3", 100),
    ]
    opinion = _opinion(
        "OrderPriorityAgent",
        target_plan=plan,
        task_inputs=deepcopy(original_tasks),
    )
    current_tasks = deepcopy(original_tasks)
    mutate(current_tasks[0])

    result = build_candidate_bound_actions(
        plan,
        current_tasks,
        _robots(),
        [opinion],
        enabled_roles=["order_priority"],
    )

    assert result.actions == []
    assert result.diagnostics[0]["reason"] == (
        "judge_candidate_task_evidence_mismatch"
    )


def test_source_opinion_hash_is_stable_across_transport_uuids() -> None:
    tasks = [_task("t1", 100), _task("t2", 8), _task("t3", 100)]
    first = _opinion("OrderPriorityAgent")
    second = deepcopy(first)
    first.update(
        {
            "opinion_id": "11111111-1111-4111-8111-111111111111",
            "timestamp": "2026-08-04T10:00:00Z",
        }
    )
    first["metadata"]["request_metadata"] = {
        "request_id": "request-a",
        "latency_ms": 10,
    }
    second.update(
        {
            "opinion_id": "22222222-2222-4222-8222-222222222222",
            "timestamp": "2026-08-04T10:00:01Z",
        }
    )
    second["metadata"]["request_metadata"] = {
        "request_id": "request-b",
        "latency_ms": 999,
    }

    first_result = build_candidate_bound_actions(
        _plan(), tasks, _robots(), [first], enabled_roles=["order_priority"]
    )
    second_result = build_candidate_bound_actions(
        _plan(), tasks, _robots(), [second], enabled_roles=["order_priority"]
    )

    assert len(first_result.actions) == len(second_result.actions) == 1
    first_evidence = first_result.actions[0].evidence
    second_evidence = second_result.actions[0].evidence
    assert first_evidence["source_opinion_id"] != second_evidence[
        "source_opinion_id"
    ]
    assert first_evidence["source_opinion_hash"] == second_evidence[
        "source_opinion_hash"
    ]
