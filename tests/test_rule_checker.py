"""Tests for deterministic rule violation checking."""

from copy import deepcopy

from hmars.core.enums import RobotStatus
from hmars.core.models import PathStep, RobotPath, ScheduleAssignment, SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.rag.rule_checker import RuleChecker
from hmars.rag.rule_chunker import RuleChunker
from hmars.rag.rule_loader import RuleLoader
from hmars.rag.rule_retriever import RuleRetriever


def test_rule_checker_detects_fault_battery_and_narrow_aisle() -> None:
    """Fault assignment, low battery long distance, and narrow aisle metrics should violate rules."""

    state = WarehouseRepository("data/sample").load_state()
    state = deepcopy(state)
    task = state.orders[0]
    robot = state.robots[0]
    robot.status = RobotStatus.FAULT
    robot.battery = 20.0
    assignment = ScheduleAssignment(
        task_id="task-rule",
        order_id=task.order_id,
        robot_id=robot.robot_id,
        path=RobotPath(
            robot_id=robot.robot_id,
            path=[PathStep(t=0, position=robot.position), PathStep(t=1, position=task.delivery_location)],
            distance=25.0,
            estimated_time=25,
        ),
    )
    plan = SchedulePlan(
        plan_id="plan-rule-check",
        strategy_name="test",
        assignments=[assignment],
        metrics={"traffic_narrow_aisle_conflict_count": 1},
    )
    generated_task = state.orders[0]
    from hmars.core.models import Task

    task_model = Task(
        task_id="task-rule",
        order_id=generated_task.order_id,
        pickup_location=generated_task.pickup_location,
        delivery_location=generated_task.delivery_location,
        required_payload=generated_task.weight,
        priority=generated_task.priority,
        deadline=generated_task.deadline,
    )
    chunks = RuleChunker().chunk_document(RuleLoader("data/sample/rules.md").load_document())
    retrieved = RuleRetriever(chunks).retrieve("fault low battery narrow aisle")
    result = RuleChecker().check_plan(plan, state, [task_model], retrieved)

    assert result.violation_count >= 3
    assert result.critical_violation_count >= 1
    assert 0 <= result.compliance_score <= 1
    assert any(violation.rule_type == "traffic" for violation in result.violations)


def test_replan_recommendation_is_not_duplicated_as_a_critical_rule() -> None:
    state = WarehouseRepository("data/sample").load_state()
    plan = SchedulePlan(
        plan_id="derived-recommendation",
        strategy_name="test",
        assignments=[],
        metrics={"recommended_next_step": "replan_required"},
    )

    result = RuleChecker().check_plan(plan, state, [], [])

    assert result.critical_violation_count == 0
    assert all(
        violation.rule_type != "replanning"
        for violation in result.violations
    )
