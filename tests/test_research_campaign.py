"""Tests for resumable formal research campaign evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hmars.monitoring.research_campaign import (
    ARTIFACT_REFERENCE_SUFFIX,
    CampaignIntegrityError,
    CampaignStateError,
    ResearchCampaign,
    hash_file,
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
    manifest = campaign.manifest
    assert manifest["git_commit"] == "a" * 40
    assert len(manifest["config_hash"]) == 64
    assert len(manifest["data_hash"]) == 64
    assert len(manifest["matrix_hash"]) == 64
    assert campaign.verify_ledger() is True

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
