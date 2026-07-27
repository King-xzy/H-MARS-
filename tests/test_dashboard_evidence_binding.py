"""Dashboard tests for manifest-bound, single-run evidence views."""

from hmars.dashboard.components.agent_view import (
    _build_evidence_consistency,
    _current_run_artifact,
    _scheduling_summary,
)
from hmars.dashboard.components.artifact_view import _manifest_artifact_rows
from hmars.dashboard.components.report_view import (
    _build_evidence_recap,
    _load_json_artifact,
    _load_run_manifest,
)
from hmars.dashboard.components.run_panel import _build_run_evidence_summary


class _ManifestClient:
    def __init__(self) -> None:
        self.artifact_calls: list[tuple[str, str]] = []

    def get_run_manifest(self, run_id: str) -> dict:
        return {
            "success": True,
            "data": {
                "run_id": run_id,
                "final_acceptance_artifact": "metrics/final_acceptance.json",
            },
            "error": None,
        }

    def get_run_artifact(self, run_id: str, artifact_path: str) -> dict:
        self.artifact_calls.append((run_id, artifact_path))
        return {
            "success": True,
            "data": {
                "run_id": run_id,
                "artifact_path": artifact_path,
                "content_type": "json",
                "content": {
                    "run_id": run_id,
                    "plan_id": "plan-final",
                    "plan_version": 2,
                    "source": "final_acceptance",
                    "data": {"final_status": "approved"},
                },
            },
            "error": None,
        }

    def list_artifacts(self, *_args, **_kwargs):
        raise AssertionError("manifest-bound views must not list latest artifacts")

    def get_artifact(self, *_args, **_kwargs):
        raise AssertionError("manifest-bound views must not read legacy latest artifacts")


def test_report_manifest_and_json_artifact_are_bound_to_explicit_run():
    client = _ManifestClient()

    manifest, manifest_error = _load_run_manifest(client, "run-a")
    acceptance, artifact_error = _load_json_artifact(
        client,
        "run-a",
        manifest["final_acceptance_artifact"],
    )

    assert manifest_error is None
    assert artifact_error is None
    assert acceptance == {"final_status": "approved"}
    assert client.artifact_calls == [("run-a", "metrics/final_acceptance.json")]


def test_agent_artifact_missing_in_manifest_never_falls_back_to_latest():
    client = _ManifestClient()

    content, source = _current_run_artifact(
        client,
        "run-a",
        {"run_id": "run-a"},
        "a2a_messages_artifact",
    )

    assert content is None
    assert "未回退到 latest artifact" in source
    assert client.artifact_calls == []


def test_run_evidence_summary_keeps_candidate_optimized_and_executed_ids_distinct():
    result = {
        "run_id": "run-a",
        "run_manifest": {
            "run_id": "run-a",
            "initial_best_plan_id": "plan-initial",
            "judge_selected_candidate_id": "plan-candidate",
            "adopted_optimized_plan_id": "plan-opt",
            "simulation_final_plan_id": "plan-runtime",
        },
        "final_acceptance": {
            "planning_quality": "excellent",
            "execution_quality": "good",
            "final_status": "approved_with_warnings",
        },
    }
    scheduling = {
        "a2a_debate": {"status": "judge_resolved"},
        "judge_decision": {"selected_plan_id": "plan-candidate"},
    }

    summary = _build_run_evidence_summary(result, scheduling, {})

    assert summary["initial_plan_id"] == "plan-initial"
    assert summary["judge_selected_candidate_id"] == "plan-candidate"
    assert summary["optimized_plan_id"] == "plan-opt"
    assert summary["final_executed_plan_id"] == "plan-runtime"
    assert summary["planning_quality"] == "excellent"
    assert summary["execution_quality"] == "good"
    assert summary["final_acceptance"] == "approved_with_warnings"
    assert summary["debate_status"] == "judge_resolved"


def test_agent_evidence_separates_initial_resolved_and_remaining_risks():
    manifest = {
        "initial_best_plan_id": "plan-initial",
        "judge_selected_candidate_id": "plan-candidate",
        "adopted_optimized_plan_id": "plan-opt",
        "simulation_final_plan_id": "plan-runtime",
    }
    scheduling = {
        "judge_decision": {
            "selected_plan_id": "plan-candidate",
            "key_risks": ["initial_unassigned_task", "initial_energy_warning"],
        },
        "a2a_debate": {"status": "judge_resolved"},
    }
    acceptance = {
        "planning_quality": "excellent",
        "execution_quality": "good",
        "final_status": "approved_with_warnings",
        "resolved_planning_risks": ["initial_unassigned_task"],
        "remaining_risks": ["soft_deadline_warning"],
    }

    evidence = _build_evidence_consistency(manifest, scheduling, acceptance)
    report_recap = _build_evidence_recap(manifest, acceptance)

    assert evidence["initial_judge_risks"] == [
        "initial_unassigned_task",
        "initial_energy_warning",
    ]
    assert evidence["resolved_risks"] == ["initial_unassigned_task"]
    assert evidence["remaining_risks"] == ["soft_deadline_warning"]
    assert evidence["debate_status"] == "judge_resolved"
    assert report_recap["final_executed_plan_id"] == "plan-runtime"


def test_manifest_bound_judge_message_terminates_debate(monkeypatch):
    monkeypatch.setattr(
        "hmars.dashboard.components.agent_view.get_last_full_run_result",
        lambda: {},
    )
    messages = [
        {
            "from_agent": "JudgeAgent",
            "payload": {
                "round_id": 3,
                "position": "decide",
                "candidate_id": "plan-candidate",
                "recommendation": "manual_review",
                "reason": "candidate-stage risk",
            },
        }
    ]

    scheduling = _scheduling_summary(
        "run-a",
        {
            "judge_selected_candidate_id": "plan-candidate",
            "adopted_optimized_plan_id": "plan-opt",
            "simulation_final_plan_id": "plan-runtime",
        },
        messages,
    )

    assert scheduling["a2a_debate"]["status"] == "judge_resolved"
    assert scheduling["judge_decision"]["selected_plan_id"] == "plan-candidate"
    assert scheduling["adopted_optimized_plan_id"] == "plan-opt"
    assert scheduling["final_executed_plan_id"] == "plan-runtime"


def test_artifact_browser_uses_only_manifest_registered_paths():
    rows = _manifest_artifact_rows(
        {
            "run_id": "run-a",
            "artifact_index": {
                "final_report": "reports/final_report.md",
                "acceptance": "final_acceptance.json",
            },
            "schedule_artifacts": [
                "schedules/initial_best_plan.json",
                "reports/final_report.md",
            ],
            "final_report_artifact": "reports/final_report.md",
            "final_acceptance_artifact": "final_acceptance.json",
        }
    )

    assert {row["相对路径"] for row in rows} == {
        "reports/final_report.md",
        "final_acceptance.json",
        "schedules/initial_best_plan.json",
    }
    report = next(row for row in rows if row["相对路径"] == "reports/final_report.md")
    assert report["run_id"] == "run-a"
    assert "final_report_artifact" in report["证据角色"]
