"""Regression tests for atomic manifests and adopted-directive reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hmars.core import run_evidence
from hmars.core.run_evidence import (
    RunEvidenceStore,
    build_final_report,
)


def _store(tmp_path: Path) -> RunEvidenceStore:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "warehouse.json").write_text("{}", encoding="utf-8")
    store = RunEvidenceStore("run-report", output_root=tmp_path / "outputs")
    store.initialize(
        data_dir=dataset,
        config={"mode": "fast_real"},
        execution_mode="fast_real",
        model="deepseek-v4-pro",
    )
    return store


def test_manifest_replace_failure_keeps_previous_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    before = json.loads(store.manifest_path.read_text(encoding="utf-8"))

    def fail_replace(_source: object, _target: object) -> None:
        raise PermissionError("simulated Windows destination lock")

    monkeypatch.setattr(run_evidence.os, "replace", fail_replace)

    with pytest.raises(PermissionError, match="destination lock"):
        store.update_manifest(status="running")

    assert json.loads(store.manifest_path.read_text(encoding="utf-8")) == before
    assert list(store.run_dir.glob(".*.tmp")) == []


def test_final_report_lists_only_directives_from_adopted_rounds(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    manifest = store.load_manifest()
    manifest.initial_best_plan_id = "plan-initial"
    manifest.judge_selected_candidate_id = "plan-initial"
    manifest.adopted_optimized_plan_id = "plan-opt"
    manifest.simulation_final_plan_id = "plan-final"
    scheduling = {
        "primary_judge_decision": {
            "decision": "approve",
            "reason": "primary_judge_reason",
            "selection_reason": "primary_effective_selection_reason",
        },
        "judge_decision": {
            "decision": "manual_review",
            "reason": "feedback_judge_reason",
        },
        "optimization_trace": {
            "rounds": [
                {
                    "round": 1,
                    "adopted": True,
                    "accepted_parameter_directives": [
                        {"parameter": "accepted_in_adopted_round"}
                    ],
                    "rejected_parameter_directives": [
                        {"parameter": "rejected_by_validator"}
                    ],
                },
                {
                    "round": 2,
                    "adopted": False,
                    "accepted_parameter_directives": [
                        {"parameter": "accepted_but_round_not_adopted"}
                    ],
                },
            ]
        },
        "llm_optimization_advice": {
            "optimization_directives": [
                {"parameter": "raw_advisor_suggestion"}
            ]
        },
    }

    report = build_final_report(
        manifest=manifest,
        scheduling=scheduling,
        simulation={},
        final_acceptance={
            "planning_quality": "good",
            "execution_quality": "excellent",
            "final_status": "approved",
            "remaining_risks": [],
        },
        runtime_conflicts={},
    )

    assert "accepted_in_adopted_round" in report
    assert "primary_judge_reason" in report
    assert "primary_effective_selection_reason" in report
    assert "feedback_judge_reason" not in report
    assert "rejected_by_validator" not in report
    assert "accepted_but_round_not_adopted" not in report
    assert "raw_advisor_suggestion" not in report
