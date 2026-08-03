"""Tests for resumable formal research campaign evidence."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import hmars.monitoring.research_campaign as research_campaign_module
from hmars.monitoring.research_campaign import (
    ARTIFACT_REFERENCE_SUFFIX,
    CampaignError,
    CampaignIntegrityError,
    CampaignStateError,
    ResearchCampaign,
    hash_file,
    hash_json,
)
from hmars.monitoring.research_artifact_store import ArtifactIntegrityError


def _create_campaign(tmp_path: Path, *, case_count: int = 1) -> tuple[ResearchCampaign, Path]:
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "tasks.json").write_text('{"tasks":[1,2]}', encoding="utf-8")
    campaign = ResearchCampaign.create(
        tmp_path / "campaign",
        campaign_id="research_20260731",
        cases=[
            {"case_id": f"case_{index:03d}", "parameters": {"seed": index}}
            for index in range(case_count)
        ],
        config={"mode": "mock", "api_key": "must-not-be-written"},
        data_paths=[data_dir],
        git_commit="a" * 40,
        metadata={"owner": "test"},
    )
    return campaign, data_dir


def _complete_case(campaign: ResearchCampaign, case_id: str = "case_000") -> tuple[str, Path]:
    claim = campaign.claim_case(case_id, resume=True)
    assert claim.should_run
    assert claim.attempt_id is not None
    output = campaign.attempt_output_dir(case_id, claim.attempt_id) / "metrics.json"
    output.write_text('{"score":0.9}', encoding="utf-8")
    stage = campaign.begin_stage(
        case_id,
        claim.attempt_id,
        "simulation",
        input_payload={"plan": "candidate-A"},
        metadata={"seed": 0},
    )
    checkpoint = stage.complete(output_paths=[output])
    campaign.complete_attempt(
        case_id,
        claim.attempt_id,
        result_summary={"score": 0.9, "success": True},
        output_paths=[output],
    )
    return claim.attempt_id, output


def test_create_records_required_structure_and_provenance(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)

    assert campaign.manifest_path.is_file()
    assert campaign.matrix_path.is_file()
    assert campaign.ledger_path.is_file()
    assert campaign.cases_dir.is_dir()
    assert campaign.attempts_dir.is_dir()
    assert campaign.checkpoints_dir.is_dir()
    assert campaign.checksums_dir.is_dir()
    assert campaign.failure_manifest_path.is_file()
    manifest = campaign.manifest
    assert manifest["git_commit"] == "a" * 40
    assert len(manifest["config_hash"]) == 64
    assert len(manifest["data_hash"]) == 64
    assert len(manifest["matrix_hash"]) == 64
    assert campaign.verify_ledger() is True
    assert campaign.verify_failure_manifest() is True

    persisted = "\n".join(
        path.read_text(encoding="utf-8")
        for path in campaign.root.rglob("*")
        if path.is_file()
    )
    assert "must-not-be-written" not in persisted
    assert "[REDACTED]" in persisted


def test_stage_checkpoint_contains_hashes_duration_and_context(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    attempt_id, _ = _complete_case(campaign)
    checkpoint_path = next(
        (campaign.checkpoints_dir / "case_000" / attempt_id).glob("stage_*.json")
    )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    assert checkpoint["stage_name"] == "simulation"
    assert checkpoint["status"] == "completed"
    assert checkpoint["duration_seconds"] >= 0
    assert len(checkpoint["input_hash"]) == 64
    assert len(checkpoint["output_hash"]) == 64
    assert checkpoint["git_commit"] == "a" * 40
    assert checkpoint["config_hash"] == campaign.manifest["config_hash"]
    assert checkpoint["data_hash"] == campaign.manifest["data_hash"]
    checksum_path = (
        campaign.checksums_dir
        / "case_000"
        / attempt_id
        / checkpoint_path.name.replace(".json", ".sha256.json")
    )
    checksum = json.loads(checksum_path.read_text(encoding="utf-8"))
    assert checksum["checkpoint_sha256"] == hash_file(checkpoint_path)


def test_resume_skips_only_when_completed_output_hashes_validate(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    first_attempt, output = _complete_case(campaign)

    skipped = campaign.claim_case("case_000", resume=True)
    assert skipped.should_skip
    assert skipped.reason == "verified_completed"

    output.write_text('{"score":0.1}', encoding="utf-8")
    retry = campaign.claim_case("case_000", resume=True)
    assert retry.should_run
    assert retry.attempt_id == "attempt_0002"
    assert retry.reason == "resume_retry"
    assert (campaign.attempts_dir / "case_000" / first_attempt / "result.json").is_file()


def test_failed_attempt_is_preserved_and_retry_uses_new_attempt(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    first = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt("case_000", first.attempt_id or "", RuntimeError("worker failed"))
    first_result = campaign.attempts_dir / "case_000" / "attempt_0001" / "result.json"
    original = first_result.read_bytes()

    retry = campaign.claim_case("case_000", resume=True)

    assert retry.attempt_id == "attempt_0002"
    assert first_result.read_bytes() == original
    with pytest.raises(CampaignStateError, match="--resume"):
        campaign.claim_case("case_000", resume=False)


def test_running_attempt_is_marked_abandoned_without_overwrite(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    first = campaign.claim_case("case_000", resume=True)
    attempt_record = campaign.attempts_dir / "case_000" / (first.attempt_id or "") / "attempt.json"
    original = attempt_record.read_bytes()

    retry = campaign.claim_case("case_000", resume=True)

    assert retry.attempt_id == "attempt_0002"
    assert attempt_record.read_bytes() == original
    recovery = campaign.attempts_dir / "case_000" / "attempt_0001" / "recovery.json"
    assert json.loads(recovery.read_text(encoding="utf-8"))["status"] == "abandoned_after_interruption"


def test_failure_manifest_preserves_all_historical_failure_outcomes(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)

    failed = campaign.claim_case("case_000", resume=True)
    failed_stage = campaign.begin_stage(
        "case_000",
        failed.attempt_id or "",
        "simulation",
        input_payload={"seed": 1},
    )
    failed_stage.fail(RuntimeError("stage failed"))
    campaign.fail_attempt(
        "case_000",
        failed.attempt_id or "",
        RuntimeError("worker failed"),
        result_summary={"partial_score": 0.2},
    )

    interrupted = campaign.claim_case("case_000", resume=True)
    campaign.begin_stage(
        "case_000",
        interrupted.attempt_id or "",
        "algorithm_scheduling",
        input_payload={"seed": 2},
    )
    timeout = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000",
        timeout.attempt_id or "",
        TimeoutError("controlled time limit"),
        result_summary={"partial_score": 0.4, "failure_type": "TimeoutError"},
    )

    _complete_case(campaign)
    manifest = campaign.rebuild_failure_manifest()

    assert manifest["failure_count"] == 3
    assert manifest["status_counts"] == {
        "failed": 1,
        "timeout": 1,
        "abandoned_after_interruption": 1,
    }
    by_attempt = {item["attempt_id"]: item for item in manifest["failures"]}
    assert set(by_attempt) == {"attempt_0001", "attempt_0002", "attempt_0003"}
    assert by_attempt["attempt_0001"]["stage"]["status"] == "failed"
    assert by_attempt["attempt_0001"]["result_summary"] == {
        "partial_score": 0.2
    }
    assert by_attempt["attempt_0001"]["terminal_result"]["sha256"]
    assert by_attempt["attempt_0002"]["terminal_status"] == (
        "abandoned_after_interruption"
    )
    assert by_attempt["attempt_0002"]["stage"]["status"] == "interrupted"
    assert by_attempt["attempt_0002"]["recovery_record"]["sha256"]
    assert by_attempt["attempt_0003"]["terminal_status"] == "timeout"
    assert by_attempt["attempt_0003"]["error_type"] == "TimeoutError"
    assert all(item["source_integrity_verified"] for item in manifest["failures"])
    assert campaign.verify_failure_manifest() is True

    locator = campaign.manifest["failure_manifest"]
    assert locator["path"] == "failure_manifest.json"
    assert locator["sha256"] == hash_file(campaign.failure_manifest_path)
    assert any(
        record["event_type"] == "failure_manifest_rebuilt"
        and record["payload"]["failure_manifest_sha256"] == locator["sha256"]
        for record in campaign._ledger_records()
    )


def test_historical_failure_tampering_cannot_be_rebuilt_or_frozen(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    failed = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000",
        failed.attempt_id or "",
        RuntimeError("original failure"),
    )
    _complete_case(campaign)
    assert campaign.verify_failure_manifest() is True

    old_result = (
        campaign.attempts_dir / "case_000" / "attempt_0001" / "result.json"
    )
    old_result.write_text('{"status":"failed","error":"tampered"}', encoding="utf-8")

    assert campaign.verify_failure_manifest() is False
    with pytest.raises(CampaignIntegrityError, match="Terminal evidence hash mismatch"):
        campaign.freeze_evidence_snapshot()


def test_failure_manifest_rebuild_is_idempotent_and_does_not_pollute_ledger(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    initial_ledger_size = len(campaign._ledger_records())

    first = campaign.rebuild_failure_manifest()
    second = campaign.rebuild_failure_manifest()

    assert first == second
    assert len(campaign._ledger_records()) == initial_ledger_size

    failed = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000", failed.attempt_id or "", RuntimeError("stable failure")
    )
    terminal_ledger_size = len(campaign._ledger_records())
    manifest_bytes = campaign.failure_manifest_path.read_bytes()
    locator = dict(campaign.manifest["failure_manifest"])

    campaign.rebuild_failure_manifest()
    campaign.rebuild_failure_manifest()

    assert len(campaign._ledger_records()) == terminal_ledger_size
    assert campaign.failure_manifest_path.read_bytes() == manifest_bytes
    assert campaign.manifest["failure_manifest"] == locator


@pytest.mark.parametrize("source_kind", ["attempt", "stage"])
def test_ledger_anchored_attempt_and_stage_tampering_cannot_be_reauthenticated(
    tmp_path: Path,
    source_kind: str,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    stage = campaign.begin_stage(
        "case_000",
        claim.attempt_id or "",
        "simulation",
        input_payload={"plan": "candidate-A"},
    )
    stage.fail(RuntimeError("controlled stage failure"))
    campaign.fail_attempt(
        "case_000", claim.attempt_id or "", RuntimeError("controlled failure")
    )
    if source_kind == "attempt":
        source_path = (
            campaign.attempts_dir
            / "case_000"
            / (claim.attempt_id or "")
            / "attempt.json"
        )
        expected = "Attempt evidence hash mismatch"
    else:
        source_path = next(
            (
                campaign.checkpoints_dir
                / "case_000"
                / (claim.attempt_id or "")
            ).glob("stage_*.json")
        )
        expected = "Stage evidence hash mismatch"
    tampered = json.loads(source_path.read_text(encoding="utf-8"))
    tampered["tampered"] = True
    source_path.write_text(json.dumps(tampered), encoding="utf-8")

    assert campaign.verify_failure_manifest() is False
    with pytest.raises(CampaignIntegrityError, match=expected):
        campaign.rebuild_failure_manifest()


def test_deleted_historical_failure_attempt_cannot_disappear_during_rebuild(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    failed = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000", failed.attempt_id or "", RuntimeError("preserved failure")
    )
    _complete_case(campaign)
    shutil.rmtree(campaign.attempts_dir / "case_000" / "attempt_0001")

    assert campaign.verify_failure_manifest() is False
    with pytest.raises(CampaignIntegrityError, match="coverage mismatch"):
        campaign.rebuild_failure_manifest()


def test_rebuild_summary_uses_only_hash_valid_completed_cases(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path, case_count=2)
    _, output = _complete_case(campaign, "case_000")
    failed = campaign.claim_case("case_001", resume=True)
    campaign.fail_attempt("case_001", failed.attempt_id or "", "expected test failure")

    summary = campaign.rebuild_summary()
    assert summary["status_counts"]["completed"] == 1
    assert summary["status_counts"]["failed"] == 1
    assert [item["case_id"] for item in summary["completed_cases"]] == ["case_000"]

    output.write_text("tampered", encoding="utf-8")
    rebuilt = campaign.rebuild_summary()
    assert rebuilt["status_counts"]["completed"] == 0
    assert rebuilt["status_counts"]["invalid_completed"] == 1


def test_evidence_snapshot_freezes_once_after_all_cases_complete(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    _complete_case(campaign)

    snapshot = campaign.freeze_evidence_snapshot()

    assert snapshot["status"] == "frozen"
    assert snapshot["summary"]["status_counts"]["completed"] == 1
    assert campaign.verify_evidence_snapshot() is True
    campaign.rebuild_summary()
    assert campaign.verify_evidence_snapshot() is True
    with pytest.raises(FileExistsError, match="cannot be overwritten"):
        campaign.freeze_evidence_snapshot()


def test_legacy_frozen_snapshot_without_failure_manifest_remains_verifiable(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    _complete_case(campaign)
    campaign.freeze_evidence_snapshot()

    snapshot = json.loads(
        campaign.evidence_snapshot_path.read_text(encoding="utf-8")
    )
    snapshot.pop("failure_manifest")
    snapshot["source_checksums"].pop("failure_manifest.json")
    campaign.evidence_snapshot_path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    snapshot_sha256 = hash_file(campaign.evidence_snapshot_path)
    sidecar_path = campaign.checksums_dir / "evidence_snapshot.sha256.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["sha256"] = snapshot_sha256
    sidecar_path.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Recreate the ledger shape produced by the pre-failure-manifest version.
    records = campaign._ledger_records()
    freeze_index = next(
        index
        for index, record in enumerate(records)
        if record["event_type"] == "evidence_snapshot_frozen"
    )
    records[freeze_index]["payload"]["snapshot_sha256"] = snapshot_sha256
    for index in range(freeze_index, len(records)):
        records[index]["previous_event_hash"] = (
            records[index - 1]["event_hash"] if index else None
        )
        unsigned = dict(records[index])
        unsigned.pop("event_hash", None)
        records[index]["event_hash"] = hash_json(unsigned)
    campaign.ledger_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for item in records
        ),
        encoding="utf-8",
    )

    assert campaign.verify_evidence_snapshot() is True


def test_freeze_refuses_incomplete_campaign(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path, case_count=2)
    _complete_case(campaign, "case_000")

    with pytest.raises(CampaignStateError, match="not every registered case"):
        campaign.freeze_evidence_snapshot()


def test_freeze_preserves_terminal_failures_without_forcing_retry(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path, case_count=2)
    _complete_case(campaign, "case_000")
    failed = campaign.claim_case("case_001", resume=True)
    campaign.fail_attempt(
        "case_001",
        failed.attempt_id or "",
        TimeoutError("controlled timeout"),
    )

    snapshot = campaign.freeze_evidence_snapshot()

    assert snapshot["summary"]["status_counts"]["completed"] == 1
    assert snapshot["summary"]["status_counts"]["failed"] == 1
    assert snapshot["summary"]["failed_cases"][0]["case_id"] == "case_001"
    assert set(snapshot["terminal_checksums"]) == {"case_000", "case_001"}
    assert snapshot["failure_manifest"]["failure_count"] == 1
    assert snapshot["failure_manifest"]["sha256"] == hash_file(
        campaign.failure_manifest_path
    )
    assert campaign.verify_evidence_snapshot() is True


def test_frozen_campaign_cannot_retry_corrupted_evidence(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    _, output = _complete_case(campaign)
    campaign.freeze_evidence_snapshot()
    output.write_text("tampered-after-freeze", encoding="utf-8")

    with pytest.raises(CampaignIntegrityError, match="create a new campaign"):
        campaign.claim_case("case_000", resume=True)


def test_environment_verification_detects_config_data_and_commit_changes(tmp_path: Path) -> None:
    campaign, data_dir = _create_campaign(tmp_path)
    campaign.verify_environment(
        config={"mode": "mock", "api_key": "another-value"},
        data_paths=[data_dir],
        git_commit="a" * 40,
    )

    with pytest.raises(CampaignIntegrityError, match="config_hash"):
        campaign.verify_environment(
            config={"mode": "fast_real"},
            data_paths=[data_dir],
            git_commit="a" * 40,
        )
    (data_dir / "tasks.json").write_text('{"tasks":[3]}', encoding="utf-8")
    with pytest.raises(CampaignIntegrityError, match="data_hash"):
        campaign.verify_environment(
            config={"mode": "mock", "api_key": "ignored"},
            data_paths=[data_dir],
            git_commit="a" * 40,
        )


@pytest.mark.parametrize(
    "invalid_commit",
    ["a" * 39, "a" * 41, "A" * 40, "not-a-commit"],
)
def test_campaign_rejects_noncanonical_git_commits(
    tmp_path: Path,
    invalid_commit: str,
) -> None:
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "tasks.json").write_text("{}", encoding="utf-8")

    with pytest.raises(CampaignError, match="40 lowercase hexadecimal"):
        ResearchCampaign.create(
            tmp_path / "campaign",
            campaign_id="invalid_commit",
            cases=[{"case_id": "case_000", "parameters": {}}],
            config={"formal_phase": False},
            data_paths=[data_dir],
            git_commit=invalid_commit,
        )


def test_formal_campaign_rejects_explicit_commit_not_matching_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "tasks.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        research_campaign_module,
        "_current_git_commit",
        lambda _root: "b" * 40,
    )

    with pytest.raises(CampaignIntegrityError, match="does not match repository HEAD"):
        ResearchCampaign.create(
            tmp_path / "formal",
            campaign_id="formal_commit_mismatch",
            cases=[{"case_id": "case_000", "parameters": {}}],
            config={"formal_phase": True},
            data_paths=[data_dir],
            git_commit="a" * 40,
            repo_root=tmp_path,
        )


def test_development_campaign_supports_synthetic_commit_unless_verification_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "tasks.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        research_campaign_module,
        "_current_git_commit",
        lambda _root: "b" * 40,
    )
    campaign = ResearchCampaign.create(
        tmp_path / "development",
        campaign_id="development_synthetic_commit",
        cases=[{"case_id": "case_000", "parameters": {}}],
        config={"formal_phase": False},
        data_paths=[data_dir],
        git_commit="a" * 40,
        repo_root=tmp_path,
    )
    assert campaign.manifest["git_commit"] == "a" * 40

    with pytest.raises(CampaignIntegrityError, match="does not match repository HEAD"):
        ResearchCampaign.create(
            tmp_path / "verified_development",
            campaign_id="development_verified_commit",
            cases=[{"case_id": "case_000", "parameters": {}}],
            config={"formal_phase": False},
            data_paths=[data_dir],
            git_commit="a" * 40,
            repo_root=tmp_path,
            verify_git_commit_against_head=True,
        )


def test_legacy_development_failure_is_readable_but_cannot_be_frozen_as_verified(
    tmp_path: Path,
) -> None:
    campaign, data_dir = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000", claim.attempt_id or "", RuntimeError("legacy failure")
    )

    # Remove v1 failure-manifest anchors and rechain the ledger to emulate a
    # campaign produced by the previous schema, rather than a tampered v1 run.
    records = [
        record
        for record in campaign._ledger_records()
        if record["event_type"] != "failure_manifest_rebuilt"
    ]
    for record in records:
        payload = record["payload"]
        if record["event_type"] == "campaign_created":
            payload.pop("failure_manifest_path", None)
            payload.pop("failure_manifest_sha256", None)
        elif record["event_type"] == "attempt_started":
            payload.pop("attempt_record", None)
            payload.pop("attempt_record_sha256", None)
        elif record["event_type"] == "attempt_failed":
            payload.pop("terminal_result", None)
            payload.pop("terminal_result_sha256", None)
            payload.pop("result_summary_hash", None)
    previous_hash = None
    for sequence, record in enumerate(records, start=1):
        record["sequence"] = sequence
        record["previous_event_hash"] = previous_hash
        unsigned = dict(record)
        unsigned.pop("event_hash", None)
        record["event_hash"] = hash_json(unsigned)
        previous_hash = record["event_hash"]
    campaign.ledger_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
            for item in records
        ),
        encoding="utf-8",
    )
    persisted_manifest = campaign.manifest
    persisted_manifest.pop("failure_manifest", None)
    persisted_manifest["paths"].pop("failure_manifest", None)
    campaign.manifest_path.write_text(
        json.dumps(
            persisted_manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    campaign.failure_manifest_path.unlink()

    summary = campaign.rebuild_summary()

    assert summary["status_counts"]["failed"] == 1
    assert summary["failure_manifest"]["failure_count"] == 1
    assert campaign.manifest["failure_manifest"]["all_sources_verified"] is False
    assert campaign.verify_failure_manifest() is False
    checks = campaign.verify_environment(
        config={"mode": "mock", "api_key": "runtime-value"},
        data_paths=[data_dir],
        git_commit="a" * 40,
    )
    assert "failure_manifest" not in checks
    with pytest.raises(CampaignIntegrityError, match="failure manifest"):
        campaign.freeze_evidence_snapshot()


def test_ledger_tampering_is_detected(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    assert campaign.verify_ledger() is True
    content = campaign.ledger_path.read_text(encoding="utf-8")
    campaign.ledger_path.write_text(content.replace("campaign_created", "campaign_changed"), encoding="utf-8")
    assert campaign.verify_ledger() is False


def test_artifacts_outside_campaign_are_rejected(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    stage = campaign.begin_stage(
        "case_000",
        claim.attempt_id or "",
        "invalid-output",
        input_payload={},
    )
    with pytest.raises(CampaignStateError, match="inside campaign root"):
        stage.complete(output_paths=[outside])


def test_large_duplicate_json_tree_is_compacted_and_deduplicated(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    output_root = campaign.attempt_output_dir(
        "case_000", claim.attempt_id or ""
    ) / "runtime"
    output_root.mkdir()
    payload = {
        "frames": [
            {"state": "stable", "robots": ["robot-01", "robot-02"]}
            for _ in range(5000)
        ]
    }
    first = output_root / "first.json"
    second = output_root / "second.json"
    serialized = json.dumps(payload)
    first.write_text(serialized, encoding="utf-8")
    second.write_text(serialized, encoding="utf-8")

    compacted = campaign.compact_json_tree(output_root)

    assert len(compacted) == 2
    assert not first.exists()
    assert not second.exists()
    references = sorted(output_root.glob(f"*{ARTIFACT_REFERENCE_SUFFIX}"))
    assert len(references) == 2
    descriptors = [
        campaign.artifact_store.read_reference(path) for path in references
    ]
    assert descriptors[0]["content_sha256"] == descriptors[1]["content_sha256"]
    assert descriptors[0]["compressed_size"] < descriptors[0]["uncompressed_size"] * 0.05
    assert len(list(campaign.artifact_store_root.rglob("*.json.gz"))) == 1
    assert campaign.read_json_artifact(reference_path=references[0]) == payload


def test_completed_directory_ref_blob_corruption_fails_without_legacy_fallback(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    output_root = campaign.attempt_output_dir(
        "case_000", claim.attempt_id or ""
    ) / "runtime"
    output_root.mkdir()
    legacy = output_root / "trace.json"
    legacy.write_text(
        json.dumps({"trace": ["same-state"] * 10000}),
        encoding="utf-8",
    )
    [compacted] = campaign.compact_json_tree(output_root)
    reference_path = campaign.root / compacted["reference_path"]
    # A separately named legacy file proves that strict reference validation
    # does not silently recover from another available JSON payload.
    legacy_fallback = output_root / "trace_legacy.json"
    legacy_fallback.write_text('{"source":"legacy"}', encoding="utf-8")
    campaign.complete_attempt(
        "case_000",
        claim.attempt_id or "",
        result_summary={"score": 1.0},
        output_paths=[output_root],
    )
    descriptor = campaign.artifact_store.read_reference(reference_path)
    blob = campaign.artifact_store_root / descriptor["blob_path"]
    blob.write_bytes(b"corrupt-gzip")

    valid, reason = campaign.validate_completed_case("case_000")

    assert valid is False
    assert "nested_artifact_ref_invalid" in reason
    with pytest.raises(ArtifactIntegrityError):
        campaign.read_json_artifact(reference_path=reference_path)
    assert campaign.read_json_artifact(legacy_path=legacy_fallback) == {
        "source": "legacy"
    }


def test_secret_like_values_in_errors_are_redacted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HMARS_LLM_API_KEY", "provider-value-without-known-prefix")
    campaign, _ = _create_campaign(tmp_path)
    claim = campaign.claim_case("case_000", resume=True)
    campaign.fail_attempt(
        "case_000",
        claim.attempt_id or "",
        RuntimeError(
            "provider rejected sk-live-1234567890ABCDEF and "
            "provider-value-without-known-prefix"
        ),
    )

    persisted = "\n".join(
        path.read_text(encoding="utf-8")
        for path in campaign.root.rglob("*")
        if path.is_file()
    )
    assert "sk-live-1234567890ABCDEF" not in persisted
    assert "provider-value-without-known-prefix" not in persisted
    assert "[REDACTED]" in persisted


def test_new_campaign_declares_empty_shared_artifact_registry(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)

    assert campaign.shared_dir.is_dir()
    registry = json.loads(campaign.shared_artifacts_path.read_text(encoding="utf-8"))
    assert registry == {
        "schema": "hmars.research-shared-artifact-registry",
        "version": 1,
        "campaign_id": "research_20260731",
        "entries": {},
    }
    assert campaign.manifest["paths"]["shared"] == "shared"
    assert campaign.manifest["paths"]["shared_artifacts"] == "shared_artifacts.json"
    assert campaign.shared_artifact_entries("replanning_baselines") == {}


def test_shared_json_artifact_is_registered_read_and_ledger_anchored(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    reference_path = (
        campaign.shared_dir
        / "replanning_baselines"
        / f"block_a{ARTIFACT_REFERENCE_SUFFIX}"
    )
    payload = {"plan": {"plan_id": "M4-baseline"}, "score": 0.91}
    bindings = {"initial_plan_block_id": "block_a", "dataset_hash": "d" * 64}

    entry = campaign.register_shared_json_artifact(
        "replanning_baselines",
        "block_a",
        reference_path,
        payload,
        bindings,
    )
    loaded, loaded_entry = campaign.read_shared_json_artifact(
        "replanning_baselines", "block_a"
    )

    assert loaded == payload
    assert loaded_entry == entry
    assert entry["bindings"] == bindings
    assert entry["reference_path"].startswith("shared/replanning_baselines/")
    assert len(entry["artifact_reference"]["content_sha256"]) == 64
    assert campaign.shared_artifact_entries("replanning_baselines") == {
        "block_a": entry
    }
    events = [
        record
        for record in campaign._ledger_records()
        if record["event_type"] == "shared_artifact_registered"
    ]
    assert len(events) == 1
    assert events[0]["payload"]["bindings_hash"] == entry["bindings_hash"]


def test_shared_artifact_existing_winner_is_verified_and_returned(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    reference_path = campaign.shared_dir / f"winner{ARTIFACT_REFERENCE_SUFFIX}"
    first = campaign.register_shared_json_artifact(
        "baselines",
        "block_1",
        reference_path,
        {"semantic_plan": "winner", "transient": "first"},
        {"block": "block_1"},
    )

    second = ResearchCampaign(campaign.root).register_shared_json_artifact(
        "baselines",
        "block_1",
        reference_path,
        {"semantic_plan": "challenger", "transient": "second"},
        {"block": "block_1"},
    )

    payload, entry = campaign.read_shared_json_artifact("baselines", "block_1")
    assert second == first == entry
    assert payload["semantic_plan"] == "winner"
    assert len(
        [
            record
            for record in campaign._ledger_records()
            if record["event_type"] == "shared_artifact_registered"
        ]
    ) == 1


def test_concurrent_shared_artifact_publication_has_one_verified_winner(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    reference_path = campaign.shared_dir / f"concurrent{ARTIFACT_REFERENCE_SUFFIX}"

    def publish(candidate: int) -> dict[str, object]:
        opened = ResearchCampaign(campaign.root)
        return opened.register_shared_json_artifact(
            "baselines",
            "block_concurrent",
            reference_path,
            {"candidate": candidate},
            {"block": "block_concurrent"},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [1, 2]))

    payload, entry = campaign.read_shared_json_artifact(
        "baselines", "block_concurrent"
    )
    assert results == [entry, entry]
    assert payload in ({"candidate": 1}, {"candidate": 2})
    registry = json.loads(campaign.shared_artifacts_path.read_text(encoding="utf-8"))
    assert list(registry["entries"]["baselines"]) == ["block_concurrent"]


@pytest.mark.parametrize("target", ["reference", "blob", "registry"])
def test_shared_artifact_missing_or_tampered_evidence_fails_closed(
    tmp_path: Path,
    target: str,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    reference_path = campaign.shared_dir / f"strict{ARTIFACT_REFERENCE_SUFFIX}"
    entry = campaign.register_shared_json_artifact(
        "baselines", "strict", reference_path, {"score": 1.0}, {"block": "strict"}
    )
    if target == "reference":
        reference_path.write_text("{}", encoding="utf-8")
    elif target == "blob":
        blob = campaign.artifact_store_root / entry["artifact_reference"]["blob_path"]
        blob.write_bytes(b"not-gzip")
    else:
        registry = json.loads(campaign.shared_artifacts_path.read_text(encoding="utf-8"))
        registry["entries"]["baselines"]["strict"]["bindings_hash"] = "0" * 64
        campaign.shared_artifacts_path.write_text(
            json.dumps(registry, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )

    with pytest.raises(CampaignIntegrityError):
        campaign.read_shared_json_artifact("baselines", "strict")


def test_freeze_seals_shared_registry_references_and_blobs(tmp_path: Path) -> None:
    campaign, _ = _create_campaign(tmp_path)
    reference_path = campaign.shared_dir / f"frozen{ARTIFACT_REFERENCE_SUFFIX}"
    entry = campaign.register_shared_json_artifact(
        "baselines", "frozen", reference_path, {"plan": "M4"}, {"block": "frozen"}
    )
    _complete_case(campaign)

    snapshot = campaign.freeze_evidence_snapshot()

    shared = snapshot["shared_artifacts"]
    assert shared["registry_sha256"] == hash_file(campaign.shared_artifacts_path)
    assert shared["entry_count"] == 1
    assert shared["entries"][0]["artifact_reference"] == entry["artifact_reference"]
    assert campaign.verify_evidence_snapshot() is True
    with pytest.raises(CampaignStateError, match="Frozen campaigns"):
        campaign.register_shared_json_artifact(
            "baselines",
            "another",
            campaign.shared_dir / f"another{ARTIFACT_REFERENCE_SUFFIX}",
            {"plan": "another"},
            {"block": "another"},
        )

    blob = campaign.artifact_store_root / entry["artifact_reference"]["blob_path"]
    blob.write_bytes(b"tampered")
    assert campaign.verify_evidence_snapshot() is False


def test_declared_shared_registry_missing_cannot_degrade_to_legacy(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    campaign.shared_artifacts_path.unlink()

    with pytest.raises(CampaignIntegrityError, match="missing"):
        campaign.shared_artifact_entries("baselines")
    with pytest.raises(CampaignIntegrityError, match="missing"):
        campaign.read_shared_json_artifact("baselines", "block")

    _complete_case(campaign)
    with pytest.raises(CampaignIntegrityError, match="missing"):
        campaign.freeze_evidence_snapshot()


def test_legacy_campaign_without_shared_contract_remains_explicitly_legacy(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    manifest = campaign.manifest
    manifest.pop("shared_artifact_registry")
    manifest["paths"].pop("shared", None)
    manifest["paths"].pop("shared_artifacts", None)
    campaign.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    campaign.shared_artifacts_path.unlink()
    shutil.rmtree(campaign.shared_dir)

    legacy = ResearchCampaign(campaign.root)
    assert legacy.shared_artifact_entries("baselines") == {}
    with pytest.raises(KeyError, match="does not declare"):
        legacy.read_shared_json_artifact("baselines", "block")
    with pytest.raises(CampaignStateError, match="Legacy campaigns"):
        legacy.register_shared_json_artifact(
            "baselines",
            "block",
            legacy.root / "shared" / f"block{ARTIFACT_REFERENCE_SUFFIX}",
            {"plan": "legacy"},
            {"block": "block"},
        )


def test_legacy_snapshot_without_shared_registry_section_remains_verifiable(
    tmp_path: Path,
) -> None:
    campaign, _ = _create_campaign(tmp_path)
    manifest = campaign.manifest
    manifest.pop("shared_artifact_registry")
    manifest["paths"].pop("shared", None)
    manifest["paths"].pop("shared_artifacts", None)
    campaign.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    campaign.shared_artifacts_path.unlink()
    shutil.rmtree(campaign.shared_dir)
    legacy = ResearchCampaign(campaign.root)
    _complete_case(legacy)

    snapshot = legacy.freeze_evidence_snapshot()

    assert "shared_artifacts" not in snapshot
    assert "shared_artifacts.json" not in snapshot["source_checksums"]
    assert legacy.verify_evidence_snapshot() is True
