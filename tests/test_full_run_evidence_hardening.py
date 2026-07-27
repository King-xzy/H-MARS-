"""Regression tests for full-run evidence lifecycle hardening."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hmars.api.run_store import InMemoryRunStore, RunStatus
from hmars.api.routes.full_run import (
    _persist_scheduling_evidence,
    _run_full,
    _simulation_replan_plan_ids,
)
from hmars.api.schemas import FullRunRequest
from hmars.core.run_evidence import RunEvidenceStore


def _created_run(store: InMemoryRunStore) -> str:
    return store.create_run(
        "full_run",
        initial_status=RunStatus.CREATED.value,
    ).run_id


@pytest.mark.parametrize("failure_point", ["runtime_config", "request_config", "initialize"])
def test_evidence_setup_failures_mark_in_memory_run_failed(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    store = InMemoryRunStore()
    run_id = _created_run(store)
    request = FullRunRequest(run_simulation=False, llm_execution_mode="mock")

    if failure_point == "runtime_config":
        monkeypatch.setattr(
            "hmars.api.routes.full_run.load_llm_runtime_config",
            lambda: (_ for _ in ()).throw(RuntimeError("runtime config failed")),
        )
    else:
        monkeypatch.setattr(
            "hmars.api.routes.full_run.load_llm_runtime_config",
            lambda: SimpleNamespace(env_model="test-model"),
        )
    if failure_point == "request_config":
        monkeypatch.setattr(
            FullRunRequest,
            "model_dump",
            lambda self, *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("request config failed")
            ),
        )
    elif failure_point == "initialize":
        monkeypatch.setattr(
            RunEvidenceStore,
            "initialize",
            lambda self, **kwargs: (_ for _ in ()).throw(
                RuntimeError("evidence initialize failed")
            ),
        )

    with pytest.raises(RuntimeError, match="failed"):
        _run_full(run_id, request, store)

    record = store.get(run_id)
    assert record is not None
    assert record.status == RunStatus.FAILED.value
    assert record.finished_at is not None
    assert record.error is not None
    assert "failed" in record.error


def test_manifest_failure_does_not_mask_original_workflow_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryRunStore()
    run_id = _created_run(store)
    request = FullRunRequest(run_simulation=False, llm_execution_mode="mock")
    original_update = RunEvidenceStore.update_manifest

    def update_manifest(self: RunEvidenceStore, **changes):
        if changes.get("status") == "failed":
            raise PermissionError("manifest is locked")
        return original_update(self, **changes)

    class FailingRunner:
        def run(self):
            raise ValueError("workflow root cause")

    monkeypatch.setattr(RunEvidenceStore, "update_manifest", update_manifest)
    monkeypatch.setattr(
        "hmars.api.routes.full_run._build_runner",
        lambda *args, **kwargs: FailingRunner(),
    )

    with pytest.raises(ValueError, match="workflow root cause"):
        _run_full(run_id, request, store)

    record = store.get(run_id)
    assert record is not None
    assert record.status == RunStatus.FAILED.value
    assert record.error == "workflow root cause"


def test_planning_cycles_keep_primary_judge_binding_and_isolate_feedback() -> None:
    evidence = RunEvidenceStore("run-phase-aware")
    evidence.initialize(
        data_dir="data/sample",
        config={"mode": "mock"},
        execution_mode="mock",
        model="mock-llm",
    )

    primary_state, primary_summary = _planning_phase(
        candidate_prefix="primary",
        judge_id="primary-a",
        adopted_id="primary-opt",
    )
    feedback_state, feedback_summary = _planning_phase(
        candidate_prefix="feedback",
        judge_id="feedback-b",
        adopted_id="feedback-opt",
    )
    _persist_scheduling_evidence(
        evidence,
        primary_state,
        primary_summary,
        phase="primary",
    )
    _persist_scheduling_evidence(
        evidence,
        feedback_state,
        feedback_summary,
        phase="simulation_feedback",
    )

    manifest = evidence.load_manifest()
    assert manifest.initial_candidate_plan_ids == ["primary-a", "primary-b"]
    assert manifest.initial_best_plan_id == "primary-a"
    assert manifest.judge_selected_candidate_id == "primary-a"
    assert manifest.adopted_optimized_plan_id == "feedback-opt"
    assert manifest.optimized_plan_ids == ["primary-opt", "feedback-opt"]
    assert [cycle["phase"] for cycle in manifest.planning_cycles] == [
        "primary",
        "simulation_feedback",
    ]
    primary_cycle, feedback_cycle = manifest.planning_cycles
    assert primary_cycle["judge_selected_candidate_id"] == "primary-a"
    assert primary_cycle["adopted_optimized_plan_id"] == "primary-opt"
    assert feedback_cycle["candidate_plan_ids"] == ["feedback-a", "feedback-b"]
    assert feedback_cycle["judge_selected_candidate_id"] == "feedback-b"
    assert feedback_cycle["adopted_optimized_plan_id"] == "feedback-opt"
    assert manifest.a2a_messages_artifact == primary_cycle["a2a_messages_artifact"]
    assert manifest.a2a_opinions_artifact == primary_cycle["a2a_opinions_artifact"]


def test_replan_plan_ids_include_only_applied_contiguous_chain() -> None:
    result = SimpleNamespace(
        initial_plan_id="plan-0",
        final_plan_id="plan-2",
        replan_results=[
            _replan("plan-0", "plan-1", success=True, applied=True),
            _replan("plan-1", "proposal-only", success=True, applied=False),
            _replan("plan-1", "failed-plan", success=False, applied=True),
            _replan("stale-plan", "unrelated-plan", success=True, applied=True),
            _replan("plan-1", "plan-2", success=True, applied=True),
        ],
    )

    assert _simulation_replan_plan_ids(result) == ["plan-1", "plan-2"]


def test_replan_plan_ids_reject_final_plan_outside_applied_chain() -> None:
    result = SimpleNamespace(
        initial_plan_id="plan-0",
        final_plan_id="plan-2",
        replan_results=[
            _replan("plan-0", "plan-1", success=True, applied=True),
            _replan("plan-1", "plan-2", success=True, applied=False),
        ],
    )

    with pytest.raises(ValueError, match="not reachable"):
        _simulation_replan_plan_ids(result)


def _planning_phase(
    *,
    candidate_prefix: str,
    judge_id: str,
    adopted_id: str,
) -> tuple[dict, dict]:
    first_id = f"{candidate_prefix}-a"
    second_id = f"{candidate_prefix}-b"
    candidates = [
        {"plan_id": first_id, "strategy_name": first_id},
        {"plan_id": second_id, "strategy_name": second_id},
    ]
    adopted = {"plan_id": adopted_id, "strategy_name": adopted_id}
    trace = {
        "final_plan_id": adopted_id,
        "rounds": [
            {
                "round": 1,
                "adopted": True,
                "new_best_plan_id": adopted_id,
            }
        ],
    }
    state = {
        "initial_candidate_plans": candidates,
        "initial_candidate_plan_ids": [first_id, second_id],
        "algorithmic_best_plan": candidates[0],
        "judge_selected_candidate_id": judge_id,
        "judge_decision": {"selected_plan_id": judge_id},
        "best_plan": adopted,
        "adopted_optimized_plan_id": adopted_id,
        "optimization_trace": trace,
        "a2a_messages": [{"message_id": f"{candidate_prefix}-message"}],
        "a2a_opinions": [{"agent_name": f"{candidate_prefix}-agent"}],
        "llm_traces": [],
        "report_markdown": f"# {candidate_prefix} planning report",
    }
    summary = {
        "plan_quality_gate": {"quality_level": "good"},
        "initial_plan_quality_gate": {"quality_level": "acceptable"},
    }
    return state, summary


def _replan(
    old_plan_id: str,
    new_plan_id: str,
    *,
    success: bool,
    applied: bool,
) -> SimpleNamespace:
    return SimpleNamespace(
        old_plan_id=old_plan_id,
        new_plan_id=new_plan_id,
        success=success,
        metadata={"execution_plan_applied": applied},
    )
