"""Tests for applied runtime replanning and simulation quality feedback."""

from copy import deepcopy

import pytest

from hmars.algorithms.path_planning_service import PathPlanningService
from hmars.algorithms.task_allocator import TaskAllocator
from hmars.core.enums import EventType
from hmars.core.models import ReplanResult, SimulationEvent
from hmars.data.repository import WarehouseRepository
from hmars.simulation import SimulationConfig, SimulationService
from hmars.simulation.replan_service import ReplanService
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.wes.wave_service import WESService


def test_successful_replan_replaces_active_plan(monkeypatch) -> None:
    """A successful validated ReplanResult must change subsequent frame plan ids."""

    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(wes["waves"], state.robots, state.warehouse_map)[0]
    plan = PathPlanningService().plan_paths(plan, state.robots, wes["tasks"], state.warehouse_map)
    state.events = [
        SimulationEvent(
            event_id="runtime-event",
            event_type=EventType.CHARGER_OCCUPIED,
            trigger_time=1,
            target_id="charger_001",
            description="runtime resource change",
        )
    ]
    replacement = deepcopy(plan)
    replacement.plan_id = "runtime-replacement-v1"
    replacement.assignments[0].planned_end_time = int(
        replacement.assignments[0].planned_end_time or 0
    ) + 1
    affected_egress_robot_ids = [
        state.robots[0].robot_id,
        state.robots[1].robot_id,
    ]
    applied_robot_scopes: list[set[str]] = []
    original_apply_plan = RuntimeStateStore.apply_plan

    def recording_apply_plan(
        self,
        new_plan,
        time_step,
        affected_task_ids=None,
        affected_robot_ids=None,
    ):  # noqa: ANN001
        applied_robot_scopes.append(set(affected_robot_ids or ()))
        return original_apply_plan(
            self,
            new_plan,
            time_step,
            affected_task_ids=affected_task_ids,
            affected_robot_ids=affected_robot_ids,
        )

    def fake_replan(self, trigger, current_state, current_plan, runtime_store, remaining_tasks):  # noqa: ANN001
        return ReplanResult(
            replan_id="replan-1",
            reason=trigger.reason,
            affected_tasks=[task.task_id for task in remaining_tasks],
            old_plan_id=current_plan.plan_id,
            new_plan_id=replacement.plan_id,
            success=True,
            metadata={
                "affected_egress_robot_ids": affected_egress_robot_ids,
            },
            new_plan=replacement,
        )

    monkeypatch.setattr(ReplanService, "replan", fake_replan)
    monkeypatch.setattr(RuntimeStateStore, "apply_plan", recording_apply_plan)
    result = SimulationService(SimulationConfig(end_time=3, max_replans=1)).run(state, plan)

    assert result.final_plan_id == replacement.plan_id
    assert result.replan_results[0].metadata["execution_plan_applied"] is True
    assert any(frame.plan_id == replacement.plan_id for frame in result.frames)
    assert applied_robot_scopes == [set(affected_egress_robot_ids)]
    assert "actual_completion" in result.quality_report
    assert "runtime_collision_events" in result.runtime_conflict_report
    assert result.quality_report["collision_count_deprecated"] is True
    assert "return_to_optimization" in result.quality_gate


def test_execution_equivalent_replan_is_benign_skip_not_applied(
    monkeypatch,
) -> None:
    """Changing only a plan ID must not manufacture a successful replan."""

    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(
        wes["waves"], state.robots, state.warehouse_map
    )[0]
    plan = PathPlanningService().plan_paths(
        plan,
        state.robots,
        wes["tasks"],
        state.warehouse_map,
    )
    state.events = [
        SimulationEvent(
            event_id="runtime-noop",
            event_type=EventType.CHARGER_OCCUPIED,
            trigger_time=1,
            target_id="charger_001",
            description="runtime resource check",
        )
    ]
    renamed = deepcopy(plan)
    renamed.plan_id = "renamed-only"

    def fake_replan(
        self,
        trigger,
        current_state,
        current_plan,
        runtime_store,
        remaining_tasks,
    ):  # noqa: ANN001
        return ReplanResult(
            replan_id="noop-replan",
            reason=trigger.reason,
            affected_tasks=[],
            old_plan_id=current_plan.plan_id,
            new_plan_id=renamed.plan_id,
            success=True,
            new_plan=renamed,
        )

    monkeypatch.setattr(ReplanService, "replan", fake_replan)
    result = SimulationService(
        SimulationConfig(end_time=3, max_replans=1)
    ).run(state, plan)

    replan = result.replan_results[0]
    assert result.final_plan_id == plan.plan_id
    assert replan.metadata["execution_plan_applied"] is False
    assert replan.skipped is True
    assert replan.skipped_reason == "no_replan_required"
    assert replan.new_plan is None
    assert replan.new_plan_id == plan.plan_id
    assert replan.metadata["benign_skip"] is True
    assert replan.metadata["fingerprint_comparison"] == "equal"
    assert replan.metadata["proposed_plan_id"] == renamed.plan_id
    assert replan.metadata["old_execution_fingerprint"] == replan.metadata[
        "new_execution_fingerprint"
    ]
    assert result.metrics["successful_replan_count"] == 0
    assert result.metrics["failed_replan_count"] == 0
    assert result.metrics["benign_skipped_replan_count"] == 1
    assert result.quality_report["replan_success"] == 1.0


@pytest.mark.parametrize("proposal_kind", ["empty", "missing"])
def test_unverifiable_replan_proposal_fails_closed_not_as_benign_skip(
    monkeypatch,
    proposal_kind: str,
) -> None:
    state = WarehouseRepository("data/sample").load_state()
    wes = WESService(current_time=0).run(state)
    plan = TaskAllocator().allocate_waves(
        wes["waves"],
        state.robots,
        state.warehouse_map,
    )[0]
    plan = PathPlanningService().plan_paths(
        plan,
        state.robots,
        wes["tasks"],
        state.warehouse_map,
    )
    state.events = [
        SimulationEvent(
            event_id="runtime-unverifiable",
            event_type=EventType.CHARGER_OCCUPIED,
            trigger_time=1,
            target_id="charger_001",
            description="runtime resource check",
        )
    ]
    empty_proposal = deepcopy(plan)
    empty_proposal.plan_id = "empty-proposal"
    empty_proposal.assignments = []
    empty_proposal.task_records = []
    empty_proposal.robot_schedules = []

    def fake_replan(
        self,
        trigger,
        current_state,
        current_plan,
        runtime_store,
        remaining_tasks,
    ):  # noqa: ANN001
        return ReplanResult(
            replan_id="unverifiable-replan",
            reason=trigger.reason,
            affected_tasks=[],
            old_plan_id=current_plan.plan_id,
            new_plan_id=empty_proposal.plan_id,
            success=True,
            new_plan=(empty_proposal if proposal_kind == "empty" else None),
        )

    monkeypatch.setattr(ReplanService, "replan", fake_replan)
    result = SimulationService(
        SimulationConfig(end_time=3, max_replans=1)
    ).run(state, plan)

    replan = result.replan_results[0]
    assert result.final_plan_id == plan.plan_id
    assert replan.success is False
    assert replan.skipped is False
    assert replan.new_plan is None
    assert replan.new_plan_id is None
    assert replan.metadata["execution_plan_applied"] is False
    assert replan.metadata["fingerprint_comparison"] == "unverifiable"
    assert replan.metadata["fingerprint_verifiable"] is False
    assert replan.metadata["replan_outcome"] == "fingerprint_unverifiable"
    assert replan.metadata["proposed_plan_id"] == empty_proposal.plan_id
    assert result.metrics["successful_replan_count"] == 0
    assert result.metrics["failed_replan_count"] == 1
    assert result.metrics["benign_skipped_replan_count"] == 0
