"""Resumable, integrity-checked campaign ledger for formal experiments.

The campaign store is deliberately independent from the scheduling algorithms.
It records what was executed, preserves failed attempts, and only permits a
completed case to be skipped after all provenance and artifact hashes pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from hmars.monitoring.research_artifact_store import (
    ArtifactStoreError,
    ResearchArtifactStore,
)


SCHEMA_VERSION = "1.0"
ARTIFACT_STORAGE_VERSION = 1
ARTIFACT_REFERENCE_SUFFIX = ".artifact-ref.json"
DEFAULT_CAS_JSON_THRESHOLD_BYTES = 64 * 1024
FAILURE_MANIFEST_SCHEMA_VERSION = "1.0"
SHARED_ARTIFACT_REGISTRY_SCHEMA = "hmars.research-shared-artifact-registry"
SHARED_ARTIFACT_REGISTRY_VERSION = 1
_CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHARED_ARTIFACT_COMPONENT_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
_GIT_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:^|_)(?:api_?key|secret|password|authorization|auth_?header|"
    r"access_?token|refresh_?token|private_?key)(?:$|_)",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")
_LIKELY_SECRET_PATTERN = re.compile(r"\b(?:sk|api)[-_][A-Za-z0-9._-]{12,}\b", re.IGNORECASE)


class CampaignError(RuntimeError):
    """Base error for invalid campaign operations."""


class CampaignIntegrityError(CampaignError):
    """Raised when persisted campaign evidence fails integrity checks."""


class CampaignStateError(CampaignError):
    """Raised when an operation is invalid for the current campaign state."""


@dataclass(frozen=True)
class CaseClaim:
    """Result of claiming a case for execution."""

    case_id: str
    action: str
    reason: str
    attempt_id: str | None = None
    attempt_dir: Path | None = None

    @property
    def should_run(self) -> bool:
        """Return whether the caller should execute the case."""

        return self.action == "run"

    @property
    def should_skip(self) -> bool:
        """Return whether a verified completed case should be skipped."""

        return self.action == "skip"


@dataclass(frozen=True)
class StageHandle:
    """In-memory timer and provenance token for one experiment stage."""

    campaign: "ResearchCampaign"
    case_id: str
    attempt_id: str
    stage_name: str
    stage_index: int
    input_hash: str
    started_at: str
    started_perf_counter: float
    metadata: Mapping[str, Any]

    def complete(
        self,
        *,
        output_paths: Iterable[str | Path] = (),
        output_payload: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a successful stage checkpoint."""

        return self.campaign.finish_stage(
            self,
            status="completed",
            output_paths=output_paths,
            output_payload=output_payload,
            metadata=metadata,
        )

    def fail(
        self,
        error: BaseException | str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a failed stage checkpoint without discarding the attempt."""

        return self.campaign.finish_stage(
            self,
            status="failed",
            error=error,
            metadata=metadata,
        )


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    """Encode JSON deterministically for content hashing."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return a SHA-256 hex digest."""

    return hashlib.sha256(value).hexdigest()


def hash_json(value: Any) -> str:
    """Hash a JSON-compatible value after canonical serialization."""

    return sha256_bytes(canonical_json_bytes(value))


def hash_file(path: str | Path) -> str:
    """Hash one file without loading it fully into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_entries(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return [{"path": path.name, "sha256": hash_file(path), "size_bytes": path.stat().st_size}]
    if not path.is_dir():
        raise FileNotFoundError(path)
    entries: list[dict[str, Any]] = []
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path).as_posix()
        entries.append(
            {
                "path": relative,
                "sha256": hash_file(child),
                "size_bytes": child.stat().st_size,
            }
        )
    return entries


def hash_paths(paths: Iterable[str | Path]) -> str:
    """Hash files/directories using stable labels and sorted file entries."""

    records: list[dict[str, Any]] = []
    normalized = sorted((Path(value).resolve() for value in paths), key=lambda item: item.as_posix())
    for index, path in enumerate(normalized):
        records.append(
            {
                "input_index": index,
                "name": path.name,
                "kind": "directory" if path.is_dir() else "file",
                "entries": _tree_entries(path),
            }
        )
    return hash_json(records)


def sanitize_for_persistence(value: Any) -> Any:
    """Redact credential-bearing fields before writing research evidence."""

    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            if _SENSITIVE_KEY_PATTERN.search(key):
                sanitized[key] = "[REDACTED]"
            else:
                sanitized[key] = sanitize_for_persistence(raw_value)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_persistence(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        redacted = _BEARER_PATTERN.sub("Bearer [REDACTED]", value)
        redacted = _LIKELY_SECRET_PATTERN.sub("[REDACTED]", redacted)
        for environment_key, environment_value in os.environ.items():
            if (
                _SENSITIVE_KEY_PATTERN.search(environment_key)
                and len(environment_value) >= 6
                and environment_value in redacted
            ):
                redacted = redacted.replace(environment_value, "[REDACTED]")
        return redacted
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _json_text(value: Any) -> str:
    return json.dumps(
        sanitize_for_persistence(value),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"


def _atomic_write_bytes(path: Path, content: bytes, *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            if path.exists():
                raise FileExistsError(path)
            try:
                os.link(temporary_path, path)
            except (AttributeError, NotImplementedError, OSError):
                if path.exists():
                    raise FileExistsError(path)
                os.replace(temporary_path, path)
            else:
                temporary_path.unlink()
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, value: Any, *, overwrite: bool = True) -> None:
    _atomic_write_bytes(path, _json_text(value).encode("utf-8"), overwrite=overwrite)


@contextmanager
def _exclusive_file_lock(
    path: Path,
    *,
    timeout_seconds: float = 30.0,
    stale_after_seconds: float = 300.0,
) -> Iterator[None]:
    """Hold a short cross-process lock used to serialize ledger replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > stale_after_seconds:
                    path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for campaign lock: {path}")
            time.sleep(0.02)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as stream:
            stream.write(str(os.getpid()))
            stream.flush()
            os.fsync(stream.fileno())
        yield
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise CampaignIntegrityError(f"Expected JSON object: {path}")
    return value


def _current_git_commit(repo_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CampaignError("Unable to resolve Git commit; pass git_commit explicitly.") from exc
    commit = completed.stdout.strip()
    return _validated_git_commit(commit, source="Git HEAD")


def _validated_git_commit(value: Any, *, source: str = "git_commit") -> str:
    """Return one exact SHA-1 commit or reject ambiguous provenance."""

    commit = str(value or "").strip()
    if not _GIT_COMMIT_PATTERN.fullmatch(commit):
        raise CampaignError(
            f"{source} must be exactly 40 lowercase hexadecimal characters."
        )
    return commit


class ResearchCampaign:
    """Manage an append-preserving, resumable formal experiment campaign."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.manifest_path = self.root / "campaign_manifest.json"
        self.matrix_path = self.root / "matrix.json"
        self.ledger_path = self.root / "ledger.jsonl"
        self.cases_dir = self.root / "cases"
        self.attempts_dir = self.root / "attempts"
        self.checkpoints_dir = self.root / "checkpoints"
        self.checksums_dir = self.root / "checksums"
        self.summary_path = self.root / "summary.json"
        self.failure_manifest_path = self.root / "failure_manifest.json"
        self.evidence_snapshot_path = self.root / "evidence_snapshot.json"
        self.shared_dir = self.root / "shared"
        self.shared_artifacts_path = self.root / "shared_artifacts.json"
        # The CAS is campaign-local.  ``ResearchArtifactStore`` creates no
        # directories while it is only being read, so opening a legacy
        # campaign remains a read-only operation until a new artifact is
        # explicitly persisted.
        self.artifact_store_root = self.root / "artifact_store"
        self.artifact_store = ResearchArtifactStore(self.artifact_store_root)
        self._thread_lock = threading.RLock()
        if not self.manifest_path.is_file() or not self.matrix_path.is_file():
            raise CampaignError(f"Campaign is not initialized: {self.root}")

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        campaign_id: str,
        cases: Sequence[Mapping[str, Any]],
        config: Mapping[str, Any],
        data_paths: Iterable[str | Path],
        git_commit: str | None = None,
        repo_root: str | Path | None = None,
        verify_git_commit_against_head: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ResearchCampaign":
        """Create a new campaign without overwriting an existing directory."""

        root_path = Path(root).resolve()
        if root_path.exists() and any(root_path.iterdir()):
            raise FileExistsError(f"Campaign directory is not empty: {root_path}")

        sanitized_config = sanitize_for_persistence(config)
        sanitized_metadata = sanitize_for_persistence(metadata or {})
        config_hash = hash_json(sanitized_config)
        data_hash = hash_paths(data_paths)
        formal_phase = bool(
            isinstance(sanitized_config, Mapping)
            and sanitized_config.get("formal_phase") is True
        )
        if git_commit is None:
            resolved_commit = _current_git_commit(
                Path(repo_root or Path.cwd()).resolve()
            )
        else:
            resolved_commit = _validated_git_commit(git_commit)
            # Unit-level development campaigns may inject a synthetic commit.
            # Explicit verification (and every formal phase) binds the request
            # to the exact current HEAD so a typo cannot be preregistered.
            if verify_git_commit_against_head or formal_phase:
                current_commit = _current_git_commit(
                    Path(repo_root or Path.cwd()).resolve()
                )
                if resolved_commit != current_commit:
                    raise CampaignIntegrityError(
                        "Explicit git_commit does not match repository HEAD: "
                        f"requested={resolved_commit}, current={current_commit}."
                    )
        registered_cases = cls._normalize_cases(cases)
        matrix = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": campaign_id,
            "cases": registered_cases,
        }
        matrix_hash = hash_json(matrix)
        created_at = utc_now()
        failure_manifest = {
            "schema_version": FAILURE_MANIFEST_SCHEMA_VERSION,
            "campaign_id": campaign_id,
            "failure_count": 0,
            "status_counts": {
                "failed": 0,
                "timeout": 0,
                "abandoned_after_interruption": 0,
            },
            "failures": [],
        }
        failure_manifest_sha256 = sha256_bytes(
            _json_text(failure_manifest).encode("utf-8")
        )
        shared_artifacts = {
            "schema": SHARED_ARTIFACT_REGISTRY_SCHEMA,
            "version": SHARED_ARTIFACT_REGISTRY_VERSION,
            "campaign_id": campaign_id,
            "entries": {},
        }
        root_path.mkdir(parents=True, exist_ok=True)
        for name in (
            "cases",
            "attempts",
            "checkpoints",
            "checksums",
            "artifact_store",
            "shared",
        ):
            (root_path / name).mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": campaign_id,
            "created_at": created_at,
            "updated_at": created_at,
            "status": "created",
            "git_commit": resolved_commit,
            "config_hash": config_hash,
            "data_hash": data_hash,
            "matrix_hash": matrix_hash,
            "case_count": len(registered_cases),
            "config": sanitized_config,
            "metadata": sanitized_metadata,
            "paths": {
                "matrix": "matrix.json",
                "ledger": "ledger.jsonl",
                "cases": "cases",
                "attempts": "attempts",
                "checkpoints": "checkpoints",
                "checksums": "checksums",
                "summary": "summary.json",
                "failure_manifest": "failure_manifest.json",
                "evidence_snapshot": "evidence_snapshot.json",
                "artifact_store": "artifact_store",
                "shared": "shared",
                "shared_artifacts": "shared_artifacts.json",
            },
            "failure_manifest": {
                "path": "failure_manifest.json",
                "sha256": failure_manifest_sha256,
                "failure_count": 0,
                "schema_version": FAILURE_MANIFEST_SCHEMA_VERSION,
                "all_sources_verified": True,
            },
            "artifact_storage": {
                "version": ARTIFACT_STORAGE_VERSION,
                "encoding": "gzip+canonical-json",
                "json_threshold_bytes": DEFAULT_CAS_JSON_THRESHOLD_BYTES,
                "reference_suffix": ARTIFACT_REFERENCE_SUFFIX,
            },
            "shared_artifact_registry": {
                "schema": SHARED_ARTIFACT_REGISTRY_SCHEMA,
                "version": SHARED_ARTIFACT_REGISTRY_VERSION,
                "path": "shared_artifacts.json",
                "root": "shared",
            },
            "credential_policy": "Credential values are redacted and must never be persisted.",
        }
        _atomic_write_json(root_path / "campaign_manifest.json", manifest, overwrite=False)
        _atomic_write_json(root_path / "matrix.json", matrix, overwrite=False)
        _atomic_write_json(
            root_path / "failure_manifest.json",
            failure_manifest,
            overwrite=False,
        )
        _atomic_write_bytes(root_path / "ledger.jsonl", b"", overwrite=False)
        _atomic_write_json(
            root_path / "shared_artifacts.json",
            shared_artifacts,
            overwrite=False,
        )
        for case_spec in registered_cases:
            case_state = {
                "schema_version": SCHEMA_VERSION,
                "campaign_id": campaign_id,
                "case_id": case_spec["case_id"],
                "input_hash": case_spec["input_hash"],
                "status": "pending",
                "attempt_count": 0,
                "current_attempt_id": None,
                "completed_attempt_id": None,
                "completion_checkpoint": None,
                "completion_checkpoint_sha256": None,
                "updated_at": created_at,
            }
            _atomic_write_json(root_path / "cases" / f"{case_spec['case_id']}.json", case_state, overwrite=False)

        campaign = cls(root_path)
        campaign._append_ledger(
            "campaign_created",
            {
                "campaign_id": campaign_id,
                "git_commit": resolved_commit,
                "config_hash": config_hash,
                "data_hash": data_hash,
                "matrix_hash": matrix_hash,
                "case_count": len(registered_cases),
                "failure_manifest_path": "failure_manifest.json",
                "failure_manifest_sha256": failure_manifest_sha256,
            },
        )
        return campaign

    @staticmethod
    def _normalize_cases(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        registered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_case in cases:
            sanitized = sanitize_for_persistence(raw_case)
            if not isinstance(sanitized, dict):
                raise CampaignError("Every case must be a mapping.")
            case_id = str(sanitized.get("case_id", "")).strip()
            if not _CASE_ID_PATTERN.fullmatch(case_id):
                raise CampaignError(
                    f"Invalid case_id {case_id!r}; use 1-128 ASCII letters, digits, '.', '_' or '-'."
                )
            if case_id in seen:
                raise CampaignError(f"Duplicate case_id: {case_id}")
            seen.add(case_id)
            parameters = sanitized.get("parameters", {})
            if not isinstance(parameters, Mapping):
                raise CampaignError(f"Case parameters must be a mapping: {case_id}")
            case_record = {
                "case_id": case_id,
                "parameters": dict(parameters),
                "metadata": sanitized.get("metadata", {}),
            }
            case_record["input_hash"] = hash_json(case_record)
            registered.append(case_record)
        return registered

    @property
    def manifest(self) -> dict[str, Any]:
        """Load the current campaign manifest."""

        return _read_json(self.manifest_path)

    @property
    def matrix(self) -> dict[str, Any]:
        """Load and verify the immutable case matrix."""

        matrix = _read_json(self.matrix_path)
        if hash_json(matrix) != self.manifest.get("matrix_hash"):
            raise CampaignIntegrityError("matrix.json no longer matches campaign_manifest.json")
        return matrix

    def case_ids(self) -> list[str]:
        """Return case identifiers in registered matrix order."""

        return [str(item["case_id"]) for item in self.matrix.get("cases", [])]

    def case_spec(self, case_id: str) -> dict[str, Any]:
        """Return one immutable matrix case specification."""

        for item in self.matrix.get("cases", []):
            if item.get("case_id") == case_id:
                return dict(item)
        raise KeyError(case_id)

    def verify_environment(
        self,
        *,
        config: Mapping[str, Any],
        data_paths: Iterable[str | Path],
        git_commit: str | None = None,
        repo_root: str | Path | None = None,
    ) -> dict[str, bool]:
        """Verify the current code/config/data identity against the manifest."""

        manifest = self.manifest
        current_commit = (
            _validated_git_commit(git_commit)
            if git_commit is not None
            else _current_git_commit(Path(repo_root or Path.cwd()).resolve())
        )
        checks = {
            "git_commit": current_commit == manifest.get("git_commit"),
            "config_hash": hash_json(sanitize_for_persistence(config)) == manifest.get("config_hash"),
            "data_hash": hash_paths(data_paths) == manifest.get("data_hash"),
            "matrix_hash": hash_json(_read_json(self.matrix_path)) == manifest.get("matrix_hash"),
            "ledger_chain": self.verify_ledger(),
        }
        failure_locator = manifest.get("failure_manifest")
        if (
            isinstance(failure_locator, Mapping)
            and (
                failure_locator.get("all_sources_verified") is not False
                or manifest.get("config", {}).get("formal_phase") is True
            )
        ):
            checks["failure_manifest"] = self.verify_failure_manifest()
        if not all(checks.values()):
            failed = ", ".join(key for key, passed in checks.items() if not passed)
            raise CampaignIntegrityError(f"Campaign environment mismatch: {failed}")
        return checks

    def iter_case_specs(self) -> Iterator[dict[str, Any]]:
        """Yield registered case specifications in deterministic order."""

        for item in self.matrix.get("cases", []):
            yield dict(item)

    def claim_case(self, case_id: str, *, resume: bool) -> CaseClaim:
        """Claim a case.

        With ``resume=True``, a completed case is skipped only if its case input,
        completion checkpoint, and every recorded output hash still validate.
        Invalid or failed/running cases receive a new append-only attempt.
        With ``resume=False``, any prior attempt is an error.
        """

        with self._thread_lock:
            case_spec = self.case_spec(case_id)
            state = self._load_case_state(case_id)
            campaign_frozen = self.manifest.get("status") == "frozen"
            attempt_count = int(state.get("attempt_count", 0) or 0)
            if attempt_count and not resume:
                raise CampaignStateError(
                    f"Case {case_id} already has {attempt_count} attempt(s); rerun with --resume."
                )
            if state.get("status") == "completed":
                valid, reason = self.validate_completed_case(case_id)
                if valid:
                    if not campaign_frozen:
                        self._append_ledger(
                            "case_skipped",
                            {"case_id": case_id, "reason": "verified_completed"},
                        )
                    return CaseClaim(case_id=case_id, action="skip", reason="verified_completed")
                if campaign_frozen:
                    raise CampaignIntegrityError(
                        f"Frozen evidence for {case_id} is invalid ({reason}); create a new campaign."
                    )
                self._append_ledger(
                    "case_completion_invalidated",
                    {"case_id": case_id, "reason": reason},
                )
            elif campaign_frozen:
                raise CampaignStateError("Frozen campaigns cannot create new attempts.")

            previous_attempt = state.get("current_attempt_id")
            if state.get("status") == "running" and previous_attempt:
                recovery_path = self.attempts_dir / case_id / str(previous_attempt) / "recovery.json"
                if not recovery_path.exists():
                    _atomic_write_json(
                        recovery_path,
                        {
                            "case_id": case_id,
                            "attempt_id": previous_attempt,
                            "status": "abandoned_after_interruption",
                            "recorded_at": utc_now(),
                        },
                        overwrite=False,
                    )
                recovery_sha256 = hash_file(recovery_path)
                self._append_ledger(
                    "attempt_abandoned",
                    {
                        "case_id": case_id,
                        "attempt_id": previous_attempt,
                        "recovery_record": self._relative(recovery_path),
                        "recovery_record_sha256": recovery_sha256,
                        "terminal_status": "abandoned_after_interruption",
                    },
                )
                self.rebuild_failure_manifest()

            attempt_number = attempt_count + 1
            attempt_id = f"attempt_{attempt_number:04d}"
            attempt_dir = self.attempts_dir / case_id / attempt_id
            attempt_dir.mkdir(parents=True, exist_ok=False)
            (attempt_dir / "outputs").mkdir()
            attempt_record = {
                "schema_version": SCHEMA_VERSION,
                "campaign_id": self.manifest["campaign_id"],
                "case_id": case_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "status": "running",
                "started_at": utc_now(),
                "case_input_hash": case_spec["input_hash"],
                "git_commit": self.manifest["git_commit"],
                "config_hash": self.manifest["config_hash"],
                "data_hash": self.manifest["data_hash"],
            }
            attempt_record_path = attempt_dir / "attempt.json"
            _atomic_write_json(attempt_record_path, attempt_record, overwrite=False)
            state.update(
                {
                    "status": "running",
                    "attempt_count": attempt_number,
                    "current_attempt_id": attempt_id,
                    "updated_at": utc_now(),
                }
            )
            _atomic_write_json(self._case_path(case_id), state)
            self._append_ledger(
                "attempt_started",
                {
                    "case_id": case_id,
                    "attempt_id": attempt_id,
                    "case_input_hash": case_spec["input_hash"],
                    "git_commit": self.manifest["git_commit"],
                    "config_hash": self.manifest["config_hash"],
                    "data_hash": self.manifest["data_hash"],
                    "attempt_record": self._relative(attempt_record_path),
                    "attempt_record_sha256": hash_file(attempt_record_path),
                },
            )
            self._set_manifest_status("running")
            return CaseClaim(
                case_id=case_id,
                action="run",
                reason="new_attempt" if attempt_number == 1 else "resume_retry",
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
            )

    def attempt_output_dir(self, case_id: str, attempt_id: str) -> Path:
        """Return the dedicated output directory for an attempt."""

        self._require_attempt(case_id, attempt_id)
        return self.attempts_dir / case_id / attempt_id / "outputs"

    def write_json_artifact(
        self,
        path: str | Path,
        value: Any,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Persist JSON in the campaign CAS and write one lightweight ref.

        ``path`` names the reference descriptor, not a plain JSON payload.  A
        caller must use the explicit ``*.artifact-ref.json`` suffix so a
        descriptor can never be mistaken for a legacy result document.
        """

        reference_path = self._campaign_local_path(path)
        if not reference_path.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
            raise CampaignStateError(
                "CAS references must use the explicit "
                f"{ARTIFACT_REFERENCE_SUFFIX!r} suffix: {reference_path}"
            )
        reference = self.artifact_store.put_json(
            sanitize_for_persistence(value)
        )
        self.artifact_store.write_reference(
            reference_path,
            reference,
            overwrite=overwrite,
        )
        return reference_path

    def read_json_artifact(
        self,
        *,
        reference_path: str | Path | None = None,
        legacy_path: str | Path | None = None,
    ) -> Any:
        """Read one explicitly selected CAS reference or legacy JSON file.

        Passing both paths is rejected.  Most importantly, selecting a CAS
        reference never falls back to ``legacy_path`` after an integrity,
        schema, or missing-blob failure.
        """

        selected_count = int(reference_path is not None) + int(legacy_path is not None)
        if selected_count != 1:
            raise ValueError("Select exactly one of reference_path or legacy_path")
        if reference_path is not None:
            selected = self._campaign_local_path(reference_path)
            if not selected.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
                raise CampaignStateError(
                    "reference_path must identify an explicit artifact-ref JSON file"
                )
            return self.artifact_store.read_artifact(reference_path=selected)
        selected = self._campaign_local_path(legacy_path)  # type: ignore[arg-type]
        if selected.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
            raise CampaignStateError(
                "legacy_path cannot identify an artifact reference descriptor"
            )
        return self.artifact_store.read_artifact(legacy_path=selected)

    @staticmethod
    def _shared_artifact_component(value: str, *, field: str) -> str:
        component = str(value).strip()
        if not _SHARED_ARTIFACT_COMPONENT_PATTERN.fullmatch(component):
            raise CampaignError(
                f"Invalid shared artifact {field} {component!r}; use 1-128 "
                "ASCII letters, digits, '.', '_' or '-'."
            )
        return component

    def _shared_registry_contract(self) -> Mapping[str, Any] | None:
        contract = self.manifest.get("shared_artifact_registry")
        if contract is None:
            return None
        if not isinstance(contract, Mapping):
            raise CampaignIntegrityError(
                "campaign_manifest shared_artifact_registry must be an object"
            )
        expected = {
            "schema": SHARED_ARTIFACT_REGISTRY_SCHEMA,
            "version": SHARED_ARTIFACT_REGISTRY_VERSION,
            "path": "shared_artifacts.json",
            "root": "shared",
        }
        if dict(contract) != expected:
            raise CampaignIntegrityError(
                "Unsupported or malformed shared artifact registry contract"
            )
        paths = self.manifest.get("paths")
        if not isinstance(paths, Mapping) or (
            paths.get("shared_artifacts") != expected["path"]
            or paths.get("shared") != expected["root"]
        ):
            raise CampaignIntegrityError(
                "Shared artifact registry paths do not match the declared contract"
            )
        return contract

    def _load_shared_artifact_registry(self) -> dict[str, Any]:
        if self._shared_registry_contract() is None:
            raise KeyError(
                "Campaign does not declare the shared artifact registry contract"
            )
        if not self.shared_artifacts_path.is_file():
            raise CampaignIntegrityError(
                "Declared shared_artifacts.json is missing"
            )
        registry = _read_json(self.shared_artifacts_path)
        if (
            set(registry) != {"schema", "version", "campaign_id", "entries"}
            or registry.get("schema") != SHARED_ARTIFACT_REGISTRY_SCHEMA
            or registry.get("version") != SHARED_ARTIFACT_REGISTRY_VERSION
            or registry.get("campaign_id") != self.manifest.get("campaign_id")
            or not isinstance(registry.get("entries"), Mapping)
        ):
            raise CampaignIntegrityError(
                "shared_artifacts.json violates its registry contract"
            )
        required_entry_fields = {
            "namespace",
            "key",
            "reference_path",
            "reference_sha256",
            "artifact_reference",
            "bindings",
            "bindings_hash",
        }
        for raw_namespace, raw_entries in registry["entries"].items():
            namespace = self._shared_artifact_component(
                str(raw_namespace), field="namespace"
            )
            if namespace != raw_namespace or not isinstance(raw_entries, Mapping):
                raise CampaignIntegrityError(
                    "Shared artifact registry namespace is not canonical"
                )
            for raw_key, raw_entry in raw_entries.items():
                key = self._shared_artifact_component(str(raw_key), field="key")
                if (
                    key != raw_key
                    or not isinstance(raw_entry, Mapping)
                    or set(raw_entry) != required_entry_fields
                    or raw_entry.get("namespace") != namespace
                    or raw_entry.get("key") != key
                ):
                    raise CampaignIntegrityError(
                        "Shared artifact registry entry structure is invalid"
                    )
                bindings = raw_entry.get("bindings")
                if (
                    not isinstance(bindings, Mapping)
                    or hash_json(bindings) != raw_entry.get("bindings_hash")
                    or not isinstance(raw_entry.get("artifact_reference"), Mapping)
                ):
                    raise CampaignIntegrityError(
                        "Shared artifact registry entry metadata is invalid"
                    )
                try:
                    self.artifact_store.validate_reference(
                        raw_entry["artifact_reference"]
                    )
                    self._shared_reference_path(
                        str(raw_entry.get("reference_path", ""))
                    )
                except (ArtifactStoreError, CampaignError) as exc:
                    raise CampaignIntegrityError(
                        "Shared artifact registry entry descriptor is invalid"
                    ) from exc
        return registry

    def _shared_reference_path(self, value: str | Path) -> Path:
        path = self._campaign_local_path(value)
        try:
            path.relative_to(self.shared_dir)
        except ValueError as exc:
            raise CampaignStateError(
                "Shared artifact references must be located below campaign shared/"
            ) from exc
        if not path.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
            raise CampaignStateError(
                "Shared artifact references must use the explicit "
                f"{ARTIFACT_REFERENCE_SUFFIX!r} suffix"
            )
        return path

    def _validate_shared_registry_entry(
        self,
        entry: Any,
        *,
        namespace: str,
        key: str,
        load_payload: bool,
    ) -> Any | None:
        if not isinstance(entry, Mapping):
            raise CampaignIntegrityError("Shared artifact registry entry must be an object")
        required_fields = {
            "namespace",
            "key",
            "reference_path",
            "reference_sha256",
            "artifact_reference",
            "bindings",
            "bindings_hash",
        }
        if set(entry) != required_fields:
            raise CampaignIntegrityError(
                "Shared artifact registry entry fields do not match the contract"
            )
        if entry.get("namespace") != namespace or entry.get("key") != key:
            raise CampaignIntegrityError("Shared artifact registry entry identity mismatch")
        bindings = entry.get("bindings")
        if not isinstance(bindings, Mapping) or hash_json(bindings) != entry.get(
            "bindings_hash"
        ):
            raise CampaignIntegrityError("Shared artifact bindings hash mismatch")
        path = self._shared_reference_path(str(entry.get("reference_path", "")))
        if not path.is_file() or hash_file(path) != entry.get("reference_sha256"):
            raise CampaignIntegrityError("Shared artifact reference is missing or modified")
        try:
            descriptor = self.artifact_store.read_reference(path)
            if dict(descriptor) != entry.get("artifact_reference"):
                raise CampaignIntegrityError(
                    "Shared artifact reference descriptor does not match the registry"
                )
            if load_payload:
                return self.artifact_store.get_json(descriptor)
        except ArtifactStoreError as exc:
            raise CampaignIntegrityError(
                f"Shared artifact reference failed strict CAS verification: {type(exc).__name__}"
            ) from exc
        return None

    def shared_artifact_entries(self, namespace: str) -> dict[str, dict[str, Any]]:
        """Return registered entries for one namespace without loading blobs.

        A campaign created before the shared-registry contract returns an empty
        mapping.  A campaign that declares the contract is always validated;
        malformed or missing registry evidence never degrades to legacy mode.
        """

        normalized_namespace = self._shared_artifact_component(
            namespace, field="namespace"
        )
        if self._shared_registry_contract() is None:
            return {}
        registry = self._load_shared_artifact_registry()
        raw_namespace = registry["entries"].get(normalized_namespace, {})
        if not isinstance(raw_namespace, Mapping):
            raise CampaignIntegrityError(
                "Shared artifact namespace entry must be an object"
            )
        result: dict[str, dict[str, Any]] = {}
        for raw_key, raw_entry in raw_namespace.items():
            normalized_key = self._shared_artifact_component(str(raw_key), field="key")
            if normalized_key != raw_key:
                raise CampaignIntegrityError("Shared artifact registry key is not canonical")
            self._validate_shared_registry_entry(
                raw_entry,
                namespace=normalized_namespace,
                key=normalized_key,
                load_payload=False,
            )
            result[normalized_key] = dict(raw_entry)
        return result

    def register_shared_json_artifact(
        self,
        namespace: str,
        key: str,
        reference_path: Path,
        value: Any,
        bindings: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Publish one immutable campaign-wide JSON artifact exactly once.

        Publication is serialized across processes.  If another process has
        already won the fixed reference, that winner is strictly verified and
        returned.  Callers must compare their domain-specific bindings and
        fingerprints against the returned winner before using it.
        """

        normalized_namespace = self._shared_artifact_component(
            namespace, field="namespace"
        )
        normalized_key = self._shared_artifact_component(key, field="key")
        if not isinstance(bindings, Mapping):
            raise CampaignError("Shared artifact bindings must be a mapping")
        if self._shared_registry_contract() is None:
            raise CampaignStateError(
                "Legacy campaigns cannot be upgraded implicitly to the shared registry contract"
            )
        if (
            self.manifest.get("status") == "frozen"
            or self.evidence_snapshot_path.exists()
        ):
            raise CampaignStateError("Frozen campaigns cannot publish shared artifacts")
        selected_reference_path = self._shared_reference_path(reference_path)
        sanitized_value = sanitize_for_persistence(value)
        sanitized_bindings = sanitize_for_persistence(bindings)
        if not isinstance(sanitized_bindings, Mapping):
            raise CampaignError("Shared artifact bindings must remain a mapping")
        proposed_reference = self.artifact_store.put_json(sanitized_value)
        with self._thread_lock:
            with _exclusive_file_lock(self.root / ".shared_artifacts.lock"):
                if (
                    self.manifest.get("status") == "frozen"
                    or self.evidence_snapshot_path.exists()
                ):
                    raise CampaignStateError(
                        "Frozen campaigns cannot publish shared artifacts"
                    )
                registry = self._load_shared_artifact_registry()
                entries = registry["entries"]
                raw_namespace = entries.setdefault(normalized_namespace, {})
                if not isinstance(raw_namespace, dict):
                    raise CampaignIntegrityError(
                        "Shared artifact namespace entry must be an object"
                    )
                existing = raw_namespace.get(normalized_key)
                if existing is not None:
                    payload = self._validate_shared_registry_entry(
                        existing,
                        namespace=normalized_namespace,
                        key=normalized_key,
                        load_payload=True,
                    )
                    existing_path = self._shared_reference_path(
                        str(existing.get("reference_path", ""))
                    )
                    if existing_path != selected_reference_path:
                        raise CampaignIntegrityError(
                            "Shared artifact key is already bound to another reference path"
                        )
                    # Deliberately do not require the proposed payload to equal
                    # the winner: workflow payloads can contain non-semantic
                    # fields.  The caller validates domain bindings/fingerprints.
                    del payload
                    return dict(existing)
                if selected_reference_path.exists():
                    raise CampaignIntegrityError(
                        "Unregistered shared artifact reference already exists"
                    )
                try:
                    self.artifact_store.write_reference(
                        selected_reference_path,
                        proposed_reference,
                        overwrite=False,
                    )
                except FileExistsError as exc:
                    raise CampaignIntegrityError(
                        "Shared artifact publication raced outside the registry lock"
                    ) from exc
                # Seal only a reference whose descriptor and blob both verify.
                self.artifact_store.get_json(
                    self.artifact_store.read_reference(selected_reference_path)
                )
                entry = {
                    "namespace": normalized_namespace,
                    "key": normalized_key,
                    "reference_path": self._relative(selected_reference_path),
                    "reference_sha256": hash_file(selected_reference_path),
                    "artifact_reference": dict(proposed_reference),
                    "bindings": dict(sanitized_bindings),
                    "bindings_hash": hash_json(sanitized_bindings),
                }
                raw_namespace[normalized_key] = entry
                _atomic_write_json(self.shared_artifacts_path, registry)
                # Freeze holds the same shared lock.  Anchor the new entry in
                # the ledger before releasing it so a concurrent freeze can
                # never observe a published-but-not-yet-anchored registry row.
                self._append_ledger(
                    "shared_artifact_registered",
                    {
                        "namespace": normalized_namespace,
                        "key": normalized_key,
                        "reference_path": entry["reference_path"],
                        "reference_sha256": entry["reference_sha256"],
                        "content_sha256": proposed_reference[
                            "content_sha256"
                        ],
                        "bindings_hash": entry["bindings_hash"],
                        "registry_sha256": hash_file(
                            self.shared_artifacts_path
                        ),
                    },
                )
        return dict(entry)

    def read_shared_json_artifact(
        self,
        namespace: str,
        key: str,
    ) -> tuple[Any, dict[str, Any]]:
        """Strictly read a registered campaign-wide JSON artifact."""

        normalized_namespace = self._shared_artifact_component(
            namespace, field="namespace"
        )
        normalized_key = self._shared_artifact_component(key, field="key")
        registry = self._load_shared_artifact_registry()
        raw_namespace = registry["entries"].get(normalized_namespace)
        if not isinstance(raw_namespace, Mapping) or normalized_key not in raw_namespace:
            raise KeyError(f"{normalized_namespace}/{normalized_key}")
        entry = raw_namespace[normalized_key]
        payload = self._validate_shared_registry_entry(
            entry,
            namespace=normalized_namespace,
            key=normalized_key,
            load_payload=True,
        )
        return payload, dict(entry)

    def _shared_artifact_snapshot_evidence(self) -> dict[str, Any] | None:
        """Build strict immutable evidence for every registered shared blob."""

        if self._shared_registry_contract() is None:
            return None
        registry = self._load_shared_artifact_registry()
        frozen_entries: list[dict[str, Any]] = []
        ledger_records = self._ledger_records()
        raw_entries = registry["entries"]
        for raw_namespace in sorted(raw_entries):
            namespace = self._shared_artifact_component(
                str(raw_namespace), field="namespace"
            )
            if namespace != raw_namespace:
                raise CampaignIntegrityError(
                    "Shared artifact registry namespace is not canonical"
                )
            namespace_entries = raw_entries[raw_namespace]
            if not isinstance(namespace_entries, Mapping):
                raise CampaignIntegrityError(
                    "Shared artifact namespace entry must be an object"
                )
            for raw_key in sorted(namespace_entries):
                key = self._shared_artifact_component(str(raw_key), field="key")
                if key != raw_key:
                    raise CampaignIntegrityError(
                        "Shared artifact registry key is not canonical"
                    )
                payload, entry = self.read_shared_json_artifact(namespace, key)
                del payload
                descriptor = entry["artifact_reference"]
                anchored = any(
                    record.get("event_type") == "shared_artifact_registered"
                    and isinstance(record.get("payload"), Mapping)
                    and record["payload"].get("namespace") == namespace
                    and record["payload"].get("key") == key
                    and record["payload"].get("reference_path")
                    == entry["reference_path"]
                    and record["payload"].get("reference_sha256")
                    == entry["reference_sha256"]
                    and record["payload"].get("content_sha256")
                    == descriptor["content_sha256"]
                    and record["payload"].get("bindings_hash")
                    == entry["bindings_hash"]
                    for record in ledger_records
                )
                if not anchored:
                    raise CampaignIntegrityError(
                        f"Shared artifact is not anchored in the ledger: {namespace}/{key}"
                    )
                frozen_entries.append(
                    {
                        "namespace": namespace,
                        "key": key,
                        "reference_path": entry["reference_path"],
                        "reference_sha256": entry["reference_sha256"],
                        "artifact_reference": dict(descriptor),
                        "bindings_hash": entry["bindings_hash"],
                    }
                )
        return {
            "schema": SHARED_ARTIFACT_REGISTRY_SCHEMA,
            "version": SHARED_ARTIFACT_REGISTRY_VERSION,
            "registry_path": self._relative(self.shared_artifacts_path),
            "registry_sha256": hash_file(self.shared_artifacts_path),
            "entry_count": len(frozen_entries),
            "entries": frozen_entries,
        }

    def compact_json_tree(
        self,
        root: str | Path,
        *,
        minimum_size_bytes: int = DEFAULT_CAS_JSON_THRESHOLD_BYTES,
    ) -> list[dict[str, Any]]:
        """Replace large JSON files below *root* with verified CAS refs.

        The source file is removed only after both the immutable blob and its
        descriptor have been published and verified.  This method is intended
        for a newly-created attempt staging directory before the stage is
        checkpointed; it never traverses the campaign CAS itself.
        """

        if minimum_size_bytes < 0:
            raise ValueError("minimum_size_bytes must be non-negative")
        tree_root = self._campaign_local_path(root)
        if not tree_root.is_dir():
            raise FileNotFoundError(tree_root)
        try:
            tree_root.relative_to(self.artifact_store_root)
        except ValueError:
            pass
        else:
            raise CampaignStateError("The artifact store cannot compact itself")

        compacted: list[dict[str, Any]] = []
        for legacy_path in sorted(tree_root.rglob("*.json")):
            if legacy_path.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
                continue
            size_bytes = legacy_path.stat().st_size
            if size_bytes < minimum_size_bytes:
                continue
            try:
                value = json.loads(legacy_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CampaignIntegrityError(
                    f"Cannot compact invalid UTF-8 JSON artifact: {legacy_path}"
                ) from exc
            reference_path = legacy_path.with_name(
                f"{legacy_path.name[:-5]}{ARTIFACT_REFERENCE_SUFFIX}"
            )
            self.write_json_artifact(reference_path, value, overwrite=False)
            reference = self.artifact_store.read_reference(reference_path)
            legacy_path.unlink()
            compacted.append(
                {
                    "legacy_path": self._relative(legacy_path),
                    "reference_path": self._relative(reference_path),
                    "content_sha256": reference["content_sha256"],
                    "uncompressed_size": reference["uncompressed_size"],
                    "compressed_size": reference["compressed_size"],
                }
            )
        return compacted

    def begin_stage(
        self,
        case_id: str,
        attempt_id: str,
        stage_name: str,
        *,
        input_payload: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> StageHandle:
        """Begin timing an experiment stage."""

        self._require_running_attempt(case_id, attempt_id)
        safe_name = self._safe_stage_name(stage_name)
        stage_root = self.checkpoints_dir / case_id / attempt_id
        existing = list(stage_root.glob("stage_*_*.json")) if stage_root.exists() else []
        stage_index = len(existing) + 1
        sanitized_input = sanitize_for_persistence(input_payload)
        handle = StageHandle(
            campaign=self,
            case_id=case_id,
            attempt_id=attempt_id,
            stage_name=safe_name,
            stage_index=stage_index,
            input_hash=hash_json(sanitized_input),
            started_at=utc_now(),
            started_perf_counter=time.perf_counter(),
            metadata=sanitize_for_persistence(metadata or {}),
        )
        self._append_ledger(
            "stage_started",
            {
                "case_id": case_id,
                "attempt_id": attempt_id,
                "stage_name": safe_name,
                "stage_index": stage_index,
                "input_hash": handle.input_hash,
            },
        )
        return handle

    def finish_stage(
        self,
        handle: StageHandle,
        *,
        status: str,
        output_paths: Iterable[str | Path] = (),
        output_payload: Any | None = None,
        error: BaseException | str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Finish a stage and persist immutable checkpoint/checksum records."""

        if handle.campaign is not self:
            raise CampaignStateError("Stage handle belongs to another campaign.")
        if status not in {"completed", "failed"}:
            raise CampaignStateError(f"Unsupported stage status: {status}")
        self._require_running_attempt(handle.case_id, handle.attempt_id)
        outputs = list(output_paths)
        if output_payload is not None:
            payload_path = (
                self.attempt_output_dir(handle.case_id, handle.attempt_id)
                / f"stage_{handle.stage_index:03d}_{handle.stage_name}.json"
            )
            _atomic_write_json(payload_path, output_payload, overwrite=False)
            outputs.append(payload_path)
        artifacts = self._artifact_records(outputs)
        output_hash = hash_json(artifacts)
        merged_metadata = dict(handle.metadata)
        merged_metadata.update(sanitize_for_persistence(metadata or {}))
        duration = max(0.0, time.perf_counter() - handle.started_perf_counter)
        record = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.manifest["campaign_id"],
            "case_id": handle.case_id,
            "attempt_id": handle.attempt_id,
            "stage_name": handle.stage_name,
            "stage_index": handle.stage_index,
            "status": status,
            "started_at": handle.started_at,
            "finished_at": utc_now(),
            "duration_seconds": round(duration, 6),
            "input_hash": handle.input_hash,
            "output_hash": output_hash,
            "outputs": artifacts,
            "git_commit": self.manifest["git_commit"],
            "config_hash": self.manifest["config_hash"],
            "data_hash": self.manifest["data_hash"],
            "metadata": merged_metadata,
            "error": self._error_record(error) if error is not None else None,
        }
        checkpoint_path = (
            self.checkpoints_dir
            / handle.case_id
            / handle.attempt_id
            / f"stage_{handle.stage_index:03d}_{handle.stage_name}.json"
        )
        _atomic_write_json(checkpoint_path, record, overwrite=False)
        checksum_record = {
            "checkpoint": self._relative(checkpoint_path),
            "checkpoint_sha256": hash_file(checkpoint_path),
            "output_hash": output_hash,
            "outputs": artifacts,
        }
        checksum_path = (
            self.checksums_dir
            / handle.case_id
            / handle.attempt_id
            / f"stage_{handle.stage_index:03d}_{handle.stage_name}.sha256.json"
        )
        _atomic_write_json(checksum_path, checksum_record, overwrite=False)
        checkpoint_sha256 = hash_file(checkpoint_path)
        checksum_sha256 = hash_file(checksum_path)
        self._append_ledger(
            f"stage_{status}",
            {
                "case_id": handle.case_id,
                "attempt_id": handle.attempt_id,
                "stage_name": handle.stage_name,
                "stage_index": handle.stage_index,
                "duration_seconds": record["duration_seconds"],
                "input_hash": handle.input_hash,
                "output_hash": output_hash,
                "checkpoint": self._relative(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "checksum": self._relative(checksum_path),
                "checksum_sha256": checksum_sha256,
            },
        )
        return record

    def complete_attempt(
        self,
        case_id: str,
        attempt_id: str,
        *,
        result_summary: Mapping[str, Any],
        output_paths: Iterable[str | Path] = (),
    ) -> dict[str, Any]:
        """Complete an attempt and seal the artifacts used for resume checks."""

        with self._thread_lock:
            attempt = self._require_running_attempt(case_id, attempt_id)
            output_dir = self.attempt_output_dir(case_id, attempt_id)
            summary_artifact = output_dir / "result_summary.artifact-ref.json"
            self.write_json_artifact(
                summary_artifact,
                result_summary,
                overwrite=False,
            )
            paths = [*output_paths, summary_artifact]
            artifacts = self._artifact_records(paths)
            checkpoint = {
                "schema_version": SCHEMA_VERSION,
                "campaign_id": self.manifest["campaign_id"],
                "case_id": case_id,
                "attempt_id": attempt_id,
                "status": "completed",
                "started_at": attempt["started_at"],
                "finished_at": utc_now(),
                "duration_seconds": self._elapsed_since(attempt["started_at"]),
                "case_input_hash": self.case_spec(case_id)["input_hash"],
                "git_commit": self.manifest["git_commit"],
                "config_hash": self.manifest["config_hash"],
                "data_hash": self.manifest["data_hash"],
                "outputs": artifacts,
                "output_hash": hash_json(artifacts),
                "artifact_storage_version": ARTIFACT_STORAGE_VERSION,
                "result_summary_artifact": self._relative(summary_artifact),
                "result_summary": sanitize_for_persistence(result_summary),
            }
            checkpoint_path = self.checkpoints_dir / case_id / attempt_id / "completion.json"
            _atomic_write_json(checkpoint_path, checkpoint, overwrite=False)
            checkpoint_sha = hash_file(checkpoint_path)
            checksum = {
                "checkpoint": self._relative(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha,
                "output_hash": checkpoint["output_hash"],
                "outputs": artifacts,
            }
            _atomic_write_json(
                self.checksums_dir / case_id / attempt_id / "completion.sha256.json",
                checksum,
                overwrite=False,
            )
            terminal = {
                "case_id": case_id,
                "attempt_id": attempt_id,
                "status": "completed",
                "finished_at": checkpoint["finished_at"],
                "duration_seconds": checkpoint["duration_seconds"],
                "completion_checkpoint": self._relative(checkpoint_path),
                "completion_checkpoint_sha256": checkpoint_sha,
            }
            result_path = (
                self.attempts_dir / case_id / attempt_id / "result.json"
            )
            _atomic_write_json(result_path, terminal, overwrite=False)
            result_sha256 = hash_file(result_path)
            state = self._load_case_state(case_id)
            state.update(
                {
                    "status": "completed",
                    "current_attempt_id": attempt_id,
                    "completed_attempt_id": attempt_id,
                    "completion_checkpoint": self._relative(checkpoint_path),
                    "completion_checkpoint_sha256": checkpoint_sha,
                    "updated_at": utc_now(),
                }
            )
            _atomic_write_json(self._case_path(case_id), state)
            self._append_ledger(
                "attempt_completed",
                {
                    "case_id": case_id,
                    "attempt_id": attempt_id,
                    "duration_seconds": checkpoint["duration_seconds"],
                    "output_hash": checkpoint["output_hash"],
                    "checkpoint": self._relative(checkpoint_path),
                    "result_summary_artifact": self._relative(summary_artifact),
                    "terminal_result": self._relative(result_path),
                    "terminal_result_sha256": result_sha256,
                },
            )
            self._refresh_campaign_status()
            return checkpoint

    def fail_attempt(
        self,
        case_id: str,
        attempt_id: str,
        error: BaseException | str,
        *,
        result_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Seal a failed attempt; a retry will always use a new attempt ID."""

        with self._thread_lock:
            attempt = self._require_running_attempt(case_id, attempt_id)
            terminal = {
                "case_id": case_id,
                "attempt_id": attempt_id,
                "status": "failed",
                "started_at": attempt["started_at"],
                "finished_at": utc_now(),
                "duration_seconds": self._elapsed_since(attempt["started_at"]),
                "error": self._error_record(error),
                "result_summary": sanitize_for_persistence(result_summary or {}),
            }
            result_path = (
                self.attempts_dir / case_id / attempt_id / "result.json"
            )
            _atomic_write_json(result_path, terminal, overwrite=False)
            result_sha256 = hash_file(result_path)
            state = self._load_case_state(case_id)
            state.update(
                {
                    "status": "failed",
                    "current_attempt_id": attempt_id,
                    "updated_at": utc_now(),
                }
            )
            _atomic_write_json(self._case_path(case_id), state)
            self._append_ledger(
                "attempt_failed",
                {
                    "case_id": case_id,
                    "attempt_id": attempt_id,
                    "duration_seconds": terminal["duration_seconds"],
                    "error": terminal["error"],
                    "terminal_result": self._relative(result_path),
                    "terminal_result_sha256": result_sha256,
                    "result_summary_hash": hash_json(
                        terminal["result_summary"]
                    ),
                },
            )
            self._refresh_campaign_status()
            self.rebuild_failure_manifest()
            return terminal

    def validate_completed_case(self, case_id: str) -> tuple[bool, str]:
        """Validate case provenance, completion checkpoint, and all artifacts."""

        try:
            state = self._load_case_state(case_id)
            if state.get("status") != "completed":
                return False, f"case_status={state.get('status')}"
            spec = self.case_spec(case_id)
            if state.get("input_hash") != spec.get("input_hash"):
                return False, "case_input_hash_mismatch"
            checkpoint_value = state.get("completion_checkpoint")
            if not checkpoint_value:
                return False, "missing_completion_checkpoint"
            checkpoint_path = self._resolve_recorded_path(str(checkpoint_value))
            if not checkpoint_path.is_file():
                return False, "completion_checkpoint_missing"
            checkpoint_sha = hash_file(checkpoint_path)
            if checkpoint_sha != state.get("completion_checkpoint_sha256"):
                return False, "completion_checkpoint_hash_mismatch"
            checkpoint = _read_json(checkpoint_path)
            manifest = self.manifest
            if checkpoint.get("campaign_id") != manifest.get("campaign_id"):
                return False, "campaign_id_mismatch"
            if checkpoint.get("case_id") != case_id:
                return False, "case_id_mismatch"
            if checkpoint.get("attempt_id") != state.get("completed_attempt_id"):
                return False, "attempt_id_mismatch"
            expected = {
                "case_input_hash": spec["input_hash"],
                "git_commit": manifest["git_commit"],
                "config_hash": manifest["config_hash"],
                "data_hash": manifest["data_hash"],
            }
            for field, value in expected.items():
                if checkpoint.get(field) != value:
                    return False, f"{field}_mismatch"
            artifacts = checkpoint.get("outputs")
            if not isinstance(artifacts, list):
                return False, "invalid_output_manifest"
            if hash_json(artifacts) != checkpoint.get("output_hash"):
                return False, "output_manifest_hash_mismatch"
            checksum_path = (
                self.checksums_dir
                / case_id
                / str(state.get("completed_attempt_id"))
                / "completion.sha256.json"
            )
            if not checksum_path.is_file():
                return False, "completion_checksum_missing"
            checksum = _read_json(checksum_path)
            if checksum.get("checkpoint_sha256") != checkpoint_sha:
                return False, "completion_checksum_mismatch"
            if checksum.get("output_hash") != checkpoint.get("output_hash"):
                return False, "completion_output_checksum_mismatch"
            for artifact in artifacts:
                valid, reason = self._validate_artifact_record(artifact)
                if not valid:
                    return False, reason
            result_summary_artifact = checkpoint.get("result_summary_artifact")
            if result_summary_artifact is not None:
                if checkpoint.get("artifact_storage_version") != ARTIFACT_STORAGE_VERSION:
                    return False, "result_summary_artifact_storage_version_mismatch"
                stored_summary = self.read_json_artifact(
                    reference_path=str(result_summary_artifact)
                )
                if not isinstance(stored_summary, Mapping):
                    return False, "result_summary_artifact_not_object"
                if hash_json(stored_summary) != hash_json(
                    sanitize_for_persistence(checkpoint.get("result_summary", {}))
                ):
                    return False, "result_summary_artifact_payload_mismatch"
            return True, "verified_completed"
        except (
            ArtifactStoreError,
            CampaignError,
            FileNotFoundError,
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            return False, f"validation_error:{type(exc).__name__}"

    @staticmethod
    def _failure_reason(error: Any, *, default: str) -> str:
        """Return a compact, redacted reason suitable for evidence tables."""

        message = ""
        if isinstance(error, Mapping):
            message = str(error.get("message") or "")
        elif error is not None:
            message = str(error)
        sanitized = str(sanitize_for_persistence(message or default))
        return re.sub(r"\s+", " ", sanitized).strip()[:4000]

    @staticmethod
    def _duration_between(started_at: Any, finished_at: Any) -> float:
        try:
            started = datetime.fromisoformat(str(started_at))
            finished = datetime.fromisoformat(str(finished_at))
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            if finished.tzinfo is None:
                finished = finished.replace(tzinfo=timezone.utc)
            return round(max(0.0, (finished - started).total_seconds()), 6)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _failure_event(
        records: Sequence[Mapping[str, Any]],
        *,
        event_type: str,
        case_id: str,
        attempt_id: str,
    ) -> Mapping[str, Any] | None:
        matches = [
            record
            for record in records
            if record.get("event_type") == event_type
            and isinstance(record.get("payload"), Mapping)
            and record["payload"].get("case_id") == case_id
            and record["payload"].get("attempt_id") == attempt_id
        ]
        return matches[-1] if matches else None

    def _failure_stage_context(
        self,
        case_id: str,
        attempt_id: str,
        ledger_records: Sequence[Mapping[str, Any]],
        *,
        interrupted: bool,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Resolve the last failed/interrupted stage and its immutable anchors."""

        stage_root = self.checkpoints_dir / case_id / attempt_id
        checkpoints: list[tuple[int, Path, dict[str, Any]]] = []
        if stage_root.is_dir():
            for path in sorted(stage_root.glob("stage_*_*.json")):
                checkpoint = _read_json(path)
                try:
                    index = int(checkpoint.get("stage_index", 0))
                except (TypeError, ValueError):
                    raise CampaignIntegrityError(
                        f"Invalid stage index in {self._relative(path)}"
                    )
                checkpoints.append((index, path, checkpoint))

        started_events = [
            record
            for record in ledger_records
            if record.get("event_type") == "stage_started"
            and isinstance(record.get("payload"), Mapping)
            and record["payload"].get("case_id") == case_id
            and record["payload"].get("attempt_id") == attempt_id
        ]
        if interrupted and started_events:
            event = started_events[-1]
            payload = event["payload"]
            try:
                latest_started_index = int(payload.get("stage_index", 0))
            except (TypeError, ValueError):
                latest_started_index = 0
            checkpoint_indexes = {item[0] for item in checkpoints}
            if latest_started_index not in checkpoint_indexes:
                return (
                    {
                        "stage_name": payload.get("stage_name"),
                        "stage_index": payload.get("stage_index"),
                        "status": "interrupted",
                        "started_at": event.get("recorded_at"),
                        "finished_at": None,
                        "duration_seconds": None,
                        "error": None,
                        "checkpoint": None,
                        "checkpoint_sha256": None,
                        "checksum": None,
                        "checksum_sha256": None,
                        "ledger_sequence": event.get("sequence"),
                        "ledger_event_hash": event.get("event_hash"),
                    },
                    bool(event.get("event_hash")),
                )

        preferred = [item for item in checkpoints if item[2].get("status") == "failed"]
        if not preferred and interrupted:
            preferred = checkpoints
        if preferred:
            index, path, checkpoint = max(preferred, key=lambda item: item[0])
            event_type = f"stage_{checkpoint.get('status')}"
            event = self._failure_event(
                ledger_records,
                event_type=event_type,
                case_id=case_id,
                attempt_id=attempt_id,
            )
            checksum_path = (
                self.checksums_dir
                / case_id
                / attempt_id
                / path.name.replace(".json", ".sha256.json")
            )
            checkpoint_sha256 = hash_file(path)
            checksum_sha256 = (
                hash_file(checksum_path) if checksum_path.is_file() else None
            )
            payload = event.get("payload", {}) if event else {}
            has_stage_anchor = bool(
                event
                and payload.get("checkpoint")
                and payload.get("checkpoint_sha256")
                and payload.get("checksum")
                and payload.get("checksum_sha256")
            )
            anchored = bool(
                has_stage_anchor
                and payload.get("checkpoint") == self._relative(path)
                and payload.get("checkpoint_sha256") == checkpoint_sha256
                and payload.get("checksum") == self._relative(checksum_path)
                and payload.get("checksum_sha256") == checksum_sha256
            )
            if has_stage_anchor and not anchored:
                raise CampaignIntegrityError(
                    f"Stage evidence hash mismatch: {case_id}/{attempt_id}/"
                    f"stage_{index:03d}"
                )
            return (
                {
                    "stage_name": checkpoint.get("stage_name"),
                    "stage_index": index,
                    "status": checkpoint.get("status"),
                    "started_at": checkpoint.get("started_at"),
                    "finished_at": checkpoint.get("finished_at"),
                    "duration_seconds": checkpoint.get("duration_seconds"),
                    "error": checkpoint.get("error"),
                    "checkpoint": self._relative(path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "checksum": (
                        self._relative(checksum_path)
                        if checksum_path.is_file()
                        else None
                    ),
                    "checksum_sha256": checksum_sha256,
                    "ledger_sequence": event.get("sequence") if event else None,
                    "ledger_event_hash": event.get("event_hash") if event else None,
                },
                anchored,
            )

        if interrupted:
            if started_events:
                event = started_events[-1]
                payload = event["payload"]
                return (
                    {
                        "stage_name": payload.get("stage_name"),
                        "stage_index": payload.get("stage_index"),
                        "status": "interrupted",
                        "started_at": event.get("recorded_at"),
                        "finished_at": None,
                        "duration_seconds": None,
                        "error": None,
                        "checkpoint": None,
                        "checkpoint_sha256": None,
                        "checksum": None,
                        "checksum_sha256": None,
                        "ledger_sequence": event.get("sequence"),
                        "ledger_event_hash": event.get("event_hash"),
                    },
                    bool(event.get("event_hash")),
                )
        return None, True

    def _build_failure_manifest_payload(self) -> dict[str, Any]:
        """Reconstruct every historical failed or interrupted attempt."""

        ledger_records = self._ledger_records()
        failures: list[dict[str, Any]] = []
        counts = {
            "failed": 0,
            "timeout": 0,
            "abandoned_after_interruption": 0,
        }
        for case_id in self.case_ids():
            case_state = self._load_case_state(case_id)
            attempt_root = self.attempts_dir / case_id
            if not attempt_root.is_dir():
                continue
            for attempt_dir in sorted(
                (path for path in attempt_root.iterdir() if path.is_dir()),
                key=lambda path: path.name,
            ):
                attempt_path = attempt_dir / "attempt.json"
                if not attempt_path.is_file():
                    raise CampaignIntegrityError(
                        f"Missing attempt record: {self._relative(attempt_dir)}"
                    )
                attempt = _read_json(attempt_path)
                attempt_id = str(attempt.get("attempt_id") or attempt_dir.name)
                if (
                    attempt_id != attempt_dir.name
                    or attempt.get("case_id") != case_id
                    or attempt.get("campaign_id") != self.manifest["campaign_id"]
                ):
                    raise CampaignIntegrityError(
                        f"Attempt identity mismatch: {self._relative(attempt_path)}"
                    )
                result_path = attempt_dir / "result.json"
                recovery_path = attempt_dir / "recovery.json"
                if result_path.is_file() and recovery_path.is_file():
                    raise CampaignIntegrityError(
                        f"Attempt has conflicting terminal records: {case_id}/{attempt_id}"
                    )

                terminal: dict[str, Any] | None = None
                terminal_path: Path | None = None
                event_type: str | None = None
                outcome: str | None = None
                category: str | None = None
                if result_path.is_file():
                    result = _read_json(result_path)
                    if result.get("status") == "completed":
                        continue
                    if result.get("status") != "failed":
                        raise CampaignIntegrityError(
                            f"Unknown attempt result status: {case_id}/{attempt_id}"
                        )
                    error = result.get("error")
                    error_type = (
                        str(error.get("type") or "Error")
                        if isinstance(error, Mapping)
                        else "Error"
                    )
                    reason = self._failure_reason(error, default="Attempt failed.")
                    timeout_text = " ".join(
                        (
                            error_type,
                            reason,
                            str(result.get("result_summary", {}).get("failure_type", ""))
                            if isinstance(result.get("result_summary"), Mapping)
                            else "",
                        )
                    ).lower()
                    is_timeout = bool(
                        re.search(r"(?:timeout|timed\s+out|time\s+limit)", timeout_text)
                    )
                    outcome = "timeout" if is_timeout else "failed"
                    category = outcome
                    event_type = "attempt_failed"
                    terminal = result
                    terminal_path = result_path
                elif recovery_path.is_file():
                    recovery = _read_json(recovery_path)
                    if recovery.get("status") != "abandoned_after_interruption":
                        raise CampaignIntegrityError(
                            f"Unknown recovery status: {case_id}/{attempt_id}"
                        )
                    error_type = "InterruptedAttempt"
                    reason = self._failure_reason(
                        None,
                        default=(
                            "Attempt was interrupted before a terminal result and "
                            "was superseded by a resume attempt."
                        ),
                    )
                    outcome = "abandoned_after_interruption"
                    category = "interrupted"
                    event_type = "attempt_abandoned"
                    terminal = recovery
                    terminal_path = recovery_path
                else:
                    is_current_running = bool(
                        case_state.get("status") == "running"
                        and case_state.get("current_attempt_id") == attempt_id
                    )
                    if is_current_running:
                        continue
                    raise CampaignIntegrityError(
                        f"Non-current attempt lacks a terminal record: {case_id}/{attempt_id}"
                    )

                assert terminal is not None and terminal_path is not None
                assert event_type is not None and outcome is not None and category is not None
                terminal_sha256 = hash_file(terminal_path)
                terminal_event = self._failure_event(
                    ledger_records,
                    event_type=event_type,
                    case_id=case_id,
                    attempt_id=attempt_id,
                )
                event_payload = terminal_event.get("payload", {}) if terminal_event else {}
                if event_type == "attempt_failed":
                    expected_path = event_payload.get("terminal_result")
                    expected_sha256 = event_payload.get("terminal_result_sha256")
                else:
                    expected_path = event_payload.get("recovery_record")
                    expected_sha256 = event_payload.get("recovery_record_sha256")
                authoritative = bool(expected_path and expected_sha256)
                if authoritative and (
                    expected_path != self._relative(terminal_path)
                    or expected_sha256 != terminal_sha256
                ):
                    raise CampaignIntegrityError(
                        f"Terminal evidence hash mismatch: {case_id}/{attempt_id}"
                    )

                attempt_sha256 = hash_file(attempt_path)
                started_event = self._failure_event(
                    ledger_records,
                    event_type="attempt_started",
                    case_id=case_id,
                    attempt_id=attempt_id,
                )
                started_payload = started_event.get("payload", {}) if started_event else {}
                has_attempt_anchor = bool(
                    started_event
                    and started_payload.get("attempt_record")
                    and started_payload.get("attempt_record_sha256")
                )
                attempt_anchored = bool(
                    has_attempt_anchor
                    and started_payload.get("attempt_record")
                    == self._relative(attempt_path)
                    and started_payload.get("attempt_record_sha256")
                    == attempt_sha256
                )
                if has_attempt_anchor and not attempt_anchored:
                    raise CampaignIntegrityError(
                        f"Attempt evidence hash mismatch: {case_id}/{attempt_id}"
                    )
                stage, stage_anchored = self._failure_stage_context(
                    case_id,
                    attempt_id,
                    ledger_records,
                    interrupted=category == "interrupted",
                )
                started_at = terminal.get("started_at") or attempt.get("started_at")
                finished_at = terminal.get("finished_at") or terminal.get("recorded_at")
                duration = terminal.get("duration_seconds")
                if duration is None:
                    duration = self._duration_between(started_at, finished_at)
                summary = (
                    terminal.get("result_summary", {})
                    if event_type == "attempt_failed"
                    else {}
                )
                source_verified = bool(
                    authoritative and attempt_anchored and stage_anchored
                )
                counts[outcome] += 1
                failures.append(
                    {
                        "failure_id": f"{case_id}/{attempt_id}",
                        "case_id": case_id,
                        "attempt_id": attempt_id,
                        "attempt_number": attempt.get("attempt_number"),
                        "terminal_status": outcome,
                        "failure_category": category,
                        "stage": stage,
                        "error_type": error_type,
                        "reason": reason,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "duration_seconds": duration,
                        "result_summary": sanitize_for_persistence(summary),
                        "case_input_hash": attempt.get("case_input_hash"),
                        "git_commit": attempt.get("git_commit"),
                        "config_hash": attempt.get("config_hash"),
                        "data_hash": attempt.get("data_hash"),
                        "attempt_record": {
                            "path": self._relative(attempt_path),
                            "sha256": attempt_sha256,
                        },
                        "terminal_result": (
                            {
                                "path": self._relative(terminal_path),
                                "sha256": terminal_sha256,
                            }
                            if event_type == "attempt_failed"
                            else None
                        ),
                        "recovery_record": (
                            {
                                "path": self._relative(terminal_path),
                                "sha256": terminal_sha256,
                            }
                            if event_type == "attempt_abandoned"
                            else None
                        ),
                        "source_ledger_event": {
                            "event_type": event_type,
                            "sequence": (
                                terminal_event.get("sequence")
                                if terminal_event
                                else None
                            ),
                            "event_hash": (
                                terminal_event.get("event_hash")
                                if terminal_event
                                else None
                            ),
                        },
                        "source_integrity_verified": source_verified,
                    }
                )
        registered_case_ids = set(self.case_ids())
        expected_failure_attempts = {
            (
                str(record["payload"].get("case_id")),
                str(record["payload"].get("attempt_id")),
            )
            for record in ledger_records
            if record.get("event_type")
            in {"attempt_failed", "attempt_abandoned"}
            and isinstance(record.get("payload"), Mapping)
            and record["payload"].get("case_id") in registered_case_ids
        }
        observed_failure_attempts = {
            (str(item["case_id"]), str(item["attempt_id"])) for item in failures
        }
        if expected_failure_attempts != observed_failure_attempts:
            missing = sorted(expected_failure_attempts - observed_failure_attempts)
            unexpected = sorted(observed_failure_attempts - expected_failure_attempts)
            raise CampaignIntegrityError(
                "Failure attempt coverage mismatch: "
                f"missing={missing}, unexpected={unexpected}."
            )
        return {
            "schema_version": FAILURE_MANIFEST_SCHEMA_VERSION,
            "campaign_id": self.manifest["campaign_id"],
            "failure_count": len(failures),
            "status_counts": counts,
            "failures": failures,
        }

    @staticmethod
    def _failure_manifest_ledger_bound(
        records: Sequence[Mapping[str, Any]],
        *,
        path: str,
        sha256: str,
    ) -> bool:
        return any(
            record.get("event_type")
            in {"campaign_created", "failure_manifest_rebuilt"}
            and isinstance(record.get("payload"), Mapping)
            and record["payload"].get("failure_manifest_path") == path
            and record["payload"].get("failure_manifest_sha256") == sha256
            for record in records
        )

    def rebuild_failure_manifest(self) -> dict[str, Any]:
        """Atomically rebuild and ledger-bind every historical failure."""

        with self._thread_lock:
            with _exclusive_file_lock(self.root / ".failure_manifest.lock"):
                if not self.verify_ledger():
                    raise CampaignIntegrityError(
                        "Cannot rebuild failure manifest: ledger hash chain is invalid."
                    )
                payload = self._build_failure_manifest_payload()
                serialized = _json_text(payload).encode("utf-8")
                sha256 = sha256_bytes(serialized)
                relative_path = self._relative(self.failure_manifest_path)
                all_sources_verified = all(
                    bool(item.get("source_integrity_verified"))
                    for item in payload["failures"]
                )
                locator = {
                    "path": relative_path,
                    "sha256": sha256,
                    "failure_count": payload["failure_count"],
                    "schema_version": FAILURE_MANIFEST_SCHEMA_VERSION,
                    "all_sources_verified": all_sources_verified,
                }
                manifest = self.manifest
                ledger_records = self._ledger_records()
                ledger_bound = self._failure_manifest_ledger_bound(
                    ledger_records,
                    path=relative_path,
                    sha256=sha256,
                )
                file_matches = bool(
                    self.failure_manifest_path.is_file()
                    and hash_file(self.failure_manifest_path) == sha256
                )
                locator_matches = manifest.get("failure_manifest") == locator
                path_matches = (
                    manifest.get("paths", {}).get("failure_manifest")
                    == relative_path
                )
                if file_matches and locator_matches and path_matches and ledger_bound:
                    return payload

                _atomic_write_bytes(self.failure_manifest_path, serialized)
                manifest.setdefault("paths", {})["failure_manifest"] = locator["path"]
                manifest["failure_manifest"] = locator
                manifest["updated_at"] = utc_now()
                _atomic_write_json(self.manifest_path, manifest)
                if not ledger_bound:
                    self._append_ledger(
                        "failure_manifest_rebuilt",
                        {
                            "failure_manifest_path": locator["path"],
                            "failure_manifest_sha256": sha256,
                            "failure_count": payload["failure_count"],
                            "all_sources_verified": all_sources_verified,
                        },
                    )
                return payload

    def verify_failure_manifest(self) -> bool:
        """Verify manifest contents, source hashes, and ledger binding."""

        try:
            manifest = self.manifest
            locator = manifest.get("failure_manifest")
            if not isinstance(locator, Mapping):
                return False
            if locator.get("path") != self._relative(self.failure_manifest_path):
                return False
            if not self.failure_manifest_path.is_file():
                return False
            sha256 = hash_file(self.failure_manifest_path)
            if sha256 != locator.get("sha256"):
                return False
            payload = _read_json(self.failure_manifest_path)
            if payload.get("schema_version") != FAILURE_MANIFEST_SCHEMA_VERSION:
                return False
            if payload.get("campaign_id") != manifest.get("campaign_id"):
                return False
            if payload.get("failure_count") != locator.get("failure_count"):
                return False
            all_sources_verified = not any(
                not bool(item.get("source_integrity_verified"))
                for item in payload.get("failures", [])
                if isinstance(item, Mapping)
            )
            if not all_sources_verified:
                return False
            if locator.get("all_sources_verified") is not True:
                return False
            expected = self._build_failure_manifest_payload()
            if hash_json(payload) != hash_json(expected):
                return False
            bound = self._failure_manifest_ledger_bound(
                self._ledger_records(),
                path=str(locator.get("path")),
                sha256=sha256,
            )
            return bound and self.verify_ledger()
        except (
            CampaignError,
            FileNotFoundError,
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            return False

    def rebuild_summary(self) -> dict[str, Any]:
        """Rebuild summary solely from registered case states and valid evidence."""

        failure_manifest = self.rebuild_failure_manifest()

        status_counts = {
            "pending": 0,
            "running": 0,
            "failed": 0,
            "completed": 0,
            "invalid_completed": 0,
        }
        completed_cases: list[dict[str, Any]] = []
        failed_cases: list[dict[str, Any]] = []
        for case_id in self.case_ids():
            state = self._load_case_state(case_id)
            status = str(state.get("status", "pending"))
            if status == "completed":
                valid, reason = self.validate_completed_case(case_id)
                if not valid:
                    status_counts["invalid_completed"] += 1
                    continue
                checkpoint = _read_json(self._resolve_recorded_path(state["completion_checkpoint"]))
                result_summary_artifact = checkpoint.get("result_summary_artifact")
                if result_summary_artifact is not None:
                    result_summary = self.read_json_artifact(
                        reference_path=str(result_summary_artifact)
                    )
                    result_summary_storage = {
                        "format": "cas_reference",
                        "path": str(result_summary_artifact),
                    }
                else:
                    # Compatibility is intentionally explicit: a legacy
                    # checkpoint has no CAS locator, so only its inline result
                    # is selected.  No failed CAS read can reach this branch.
                    result_summary = checkpoint.get("result_summary", {})
                    result_summary_storage = {
                        "format": "legacy_inline",
                        "path": None,
                    }
                status_counts["completed"] += 1
                completed_cases.append(
                    {
                        "case_id": case_id,
                        "attempt_id": state.get("completed_attempt_id"),
                        "case_input_hash": checkpoint.get("case_input_hash"),
                        "output_hash": checkpoint.get("output_hash"),
                        "duration_seconds": checkpoint.get("duration_seconds"),
                        "result_summary": result_summary,
                        "result_summary_storage": result_summary_storage,
                    }
                )
            elif status in status_counts:
                status_counts[status] += 1
                if status == "failed":
                    attempt_id = state.get("current_attempt_id")
                    result_path = (
                        self.attempts_dir
                        / case_id
                        / str(attempt_id)
                        / "result.json"
                    )
                    terminal = (
                        _read_json(result_path)
                        if attempt_id and result_path.is_file()
                        else {}
                    )
                    failed_cases.append(
                        {
                            "case_id": case_id,
                            "attempt_id": attempt_id,
                            "case_input_hash": state.get("input_hash"),
                            "duration_seconds": terminal.get(
                                "duration_seconds"
                            ),
                            "error": terminal.get("error"),
                            "result_summary": terminal.get(
                                "result_summary", {}
                            ),
                            "terminal_result_sha256": (
                                hash_file(result_path)
                                if result_path.is_file()
                                else None
                            ),
                        }
                    )
            else:
                status_counts["pending"] += 1
        summary = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.manifest["campaign_id"],
            "generated_at": utc_now(),
            "git_commit": self.manifest["git_commit"],
            "config_hash": self.manifest["config_hash"],
            "data_hash": self.manifest["data_hash"],
            "matrix_hash": self.manifest["matrix_hash"],
            "case_count": len(self.case_ids()),
            "status_counts": status_counts,
            "completed_cases": completed_cases,
            "failed_cases": failed_cases,
            "failure_manifest": {
                "path": self._relative(self.failure_manifest_path),
                "sha256": hash_file(self.failure_manifest_path),
                "failure_count": failure_manifest["failure_count"],
            },
        }
        _atomic_write_json(self.summary_path, summary)
        self._append_ledger(
            "summary_rebuilt",
            {
                "completed_count": status_counts["completed"],
                "invalid_completed_count": status_counts["invalid_completed"],
                "summary_sha256": hash_file(self.summary_path),
            },
        )
        return summary

    def freeze_evidence_snapshot(self) -> dict[str, Any]:
        """Freeze the thesis evidence snapshot once; never overwrite it."""

        if self.evidence_snapshot_path.exists():
            raise FileExistsError(
                f"Evidence snapshot is frozen and cannot be overwritten: {self.evidence_snapshot_path}"
            )
        summary = self.rebuild_summary()
        counts = summary["status_counts"]
        terminal_count = counts["completed"] + counts["failed"]
        if (
            terminal_count != summary["case_count"]
            or counts["pending"]
            or counts["running"]
            or counts["invalid_completed"]
        ):
            raise CampaignStateError(
                "Cannot freeze evidence: not every registered case is in a "
                "hash-valid terminal completed/failed state; retries are not "
                "required to force all cases to succeed."
            )
        if not self.verify_failure_manifest():
            raise CampaignIntegrityError(
                "Cannot freeze evidence: failure manifest or one of its "
                "historical terminal sources is invalid."
            )
        if not self.verify_ledger():
            raise CampaignIntegrityError("Cannot freeze evidence: ledger hash chain is invalid.")
        terminal_checksums: dict[str, dict[str, Any]] = {}
        for case_id in self.case_ids():
            state = self._load_case_state(case_id)
            if state.get("status") == "completed":
                checkpoint = self._resolve_recorded_path(
                    str(state["completion_checkpoint"])
                )
                terminal_checksums[case_id] = {
                    "status": "completed",
                    "path": self._relative(checkpoint),
                    "sha256": hash_file(checkpoint),
                }
            elif state.get("status") == "failed":
                attempt_id = str(state.get("current_attempt_id"))
                result_path = (
                    self.attempts_dir / case_id / attempt_id / "result.json"
                )
                terminal_checksums[case_id] = {
                    "status": "failed",
                    "path": self._relative(result_path),
                    "sha256": hash_file(result_path),
                }
        return self._freeze_snapshot_under_shared_lock(summary, terminal_checksums)

    def _freeze_snapshot_under_shared_lock(
        self,
        summary: Mapping[str, Any],
        terminal_checksums: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Atomically exclude shared publication while sealing the snapshot."""

        with self._thread_lock:
            with _exclusive_file_lock(self.root / ".shared_artifacts.lock"):
                if self.evidence_snapshot_path.exists():
                    raise FileExistsError(
                        "Evidence snapshot is frozen and cannot be overwritten: "
                        f"{self.evidence_snapshot_path}"
                    )
                ledger_records = self._ledger_records()
                shared_artifacts = self._shared_artifact_snapshot_evidence()
                source_checksums = {
                    "matrix.json": hash_file(self.matrix_path),
                    "failure_manifest.json": hash_file(self.failure_manifest_path),
                }
                if shared_artifacts is not None:
                    source_checksums["shared_artifacts.json"] = hash_file(
                        self.shared_artifacts_path
                    )
                manifest = self.manifest
                snapshot = {
                    "schema_version": SCHEMA_VERSION,
                    "campaign_id": manifest["campaign_id"],
                    "frozen_at": utc_now(),
                    "status": "frozen",
                    "git_commit": manifest["git_commit"],
                    "config_hash": manifest["config_hash"],
                    "data_hash": manifest["data_hash"],
                    "matrix_hash": manifest["matrix_hash"],
                    "ledger_chain_head": (
                        ledger_records[-1]["event_hash"] if ledger_records else None
                    ),
                    "ledger_sequence": (
                        ledger_records[-1]["sequence"] if ledger_records else 0
                    ),
                    "source_checksums": source_checksums,
                    "failure_manifest": {
                        "path": self._relative(self.failure_manifest_path),
                        "sha256": hash_file(self.failure_manifest_path),
                        "failure_count": summary["failure_manifest"]["failure_count"],
                    },
                    "terminal_checksums": dict(terminal_checksums),
                    "summary_hash": hash_json(summary),
                    "summary": dict(summary),
                    "flow_policy": (
                        "All registered completed and failed terminal cases are "
                        "frozen; failure/timeout cases remain in analysis denominators."
                    ),
                }
                if shared_artifacts is not None:
                    snapshot["shared_artifacts"] = shared_artifacts
                _atomic_write_json(
                    self.evidence_snapshot_path,
                    snapshot,
                    overwrite=False,
                )
                sidecar = {
                    "artifact": "evidence_snapshot.json",
                    "sha256": hash_file(self.evidence_snapshot_path),
                    "frozen_at": snapshot["frozen_at"],
                }
                _atomic_write_json(
                    self.checksums_dir / "evidence_snapshot.sha256.json",
                    sidecar,
                    overwrite=False,
                )
                self._append_ledger(
                    "evidence_snapshot_frozen",
                    {"snapshot_sha256": sidecar["sha256"]},
                )
                self._set_manifest_status("frozen")
                return snapshot

    def verify_evidence_snapshot(self) -> bool:
        """Verify the frozen snapshot and its sidecar checksum."""

        if not self.evidence_snapshot_path.is_file():
            return False
        sidecar_path = self.checksums_dir / "evidence_snapshot.sha256.json"
        if not sidecar_path.is_file():
            return False
        sidecar = _read_json(sidecar_path)
        if hash_file(self.evidence_snapshot_path) != sidecar.get("sha256"):
            return False
        snapshot = _read_json(self.evidence_snapshot_path)
        sources = snapshot.get("source_checksums", {})
        # The ledger and manifest intentionally advance when the freeze is logged;
        # verify immutable sources here and rely on the ledger chain separately.
        frozen_failure = snapshot.get("failure_manifest")
        frozen_shared = snapshot.get("shared_artifacts")
        shared_contract = self._shared_registry_contract()
        if frozen_shared is None and shared_contract is not None:
            return False
        if frozen_shared is not None and shared_contract is None:
            return False
        source_names = ["matrix.json"]
        if frozen_failure is not None:
            source_names.append("failure_manifest.json")
        if frozen_shared is not None:
            source_names.append("shared_artifacts.json")
        for relative in source_names:
            expected = sources.get(relative)
            source_path = self.root / relative
            if (
                not expected
                or not source_path.is_file()
                or hash_file(source_path) != expected
            ):
                return False
        if frozen_failure is not None:
            if not isinstance(frozen_failure, Mapping):
                return False
            if (
                frozen_failure.get("path")
                != self._relative(self.failure_manifest_path)
                or frozen_failure.get("sha256")
                != hash_file(self.failure_manifest_path)
            ):
                return False
            if not self.verify_failure_manifest():
                return False
        if frozen_shared is not None:
            if not isinstance(frozen_shared, Mapping):
                return False
            try:
                current_shared = self._shared_artifact_snapshot_evidence()
            except (
                CampaignError,
                ArtifactStoreError,
                OSError,
                ValueError,
                TypeError,
                json.JSONDecodeError,
            ):
                return False
            if current_shared != frozen_shared:
                return False
        terminal_checksums = snapshot.get("terminal_checksums", {})
        if not isinstance(terminal_checksums, Mapping):
            return False
        if set(terminal_checksums) != set(self.case_ids()):
            return False
        for case_id, raw_record in terminal_checksums.items():
            if not isinstance(raw_record, Mapping):
                return False
            try:
                path = self._resolve_recorded_path(str(raw_record["path"]))
            except (KeyError, CampaignIntegrityError):
                return False
            if not path.is_file() or hash_file(path) != raw_record.get("sha256"):
                return False
            if raw_record.get("status") == "completed":
                valid, _reason = self.validate_completed_case(str(case_id))
                if not valid:
                    return False
            elif raw_record.get("status") != "failed":
                return False
        if hash_json(snapshot.get("summary")) != snapshot.get("summary_hash"):
            return False
        manifest = self.manifest
        for field in ("campaign_id", "git_commit", "config_hash", "data_hash", "matrix_hash"):
            if manifest.get(field) != snapshot.get(field):
                return False
        try:
            records = self._ledger_records()
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False
        sequence = int(snapshot.get("ledger_sequence", 0) or 0)
        if sequence:
            if len(records) < sequence:
                return False
            if records[sequence - 1].get("event_hash") != snapshot.get("ledger_chain_head"):
                return False
        snapshot_sha256 = sidecar.get("sha256")
        if not any(
            record.get("event_type") == "evidence_snapshot_frozen"
            and isinstance(record.get("payload"), Mapping)
            and record["payload"].get("snapshot_sha256") == snapshot_sha256
            for record in records
        ):
            return False
        return self.verify_ledger()

    def verify_ledger(self) -> bool:
        """Verify sequence numbers and the append-only ledger hash chain."""

        if not self.ledger_path.exists():
            return False
        previous_hash: str | None = None
        expected_sequence = 1
        try:
            with self.ledger_path.open("r", encoding="utf-8") as stream:
                for raw_line in stream:
                    if not raw_line.strip():
                        continue
                    record = json.loads(raw_line)
                    event_hash = record.pop("event_hash", None)
                    if record.get("sequence") != expected_sequence:
                        return False
                    if record.get("previous_event_hash") != previous_hash:
                        return False
                    if event_hash != hash_json(record):
                        return False
                    previous_hash = event_hash
                    expected_sequence += 1
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False
        return True

    def _append_ledger(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._thread_lock:
            with _exclusive_file_lock(self.root / ".ledger.lock"):
                records = self._ledger_records()
                previous_hash = records[-1].get("event_hash") if records else None
                record = {
                    "sequence": len(records) + 1,
                    "event_id": str(uuid.uuid4()),
                    "event_type": event_type,
                    "recorded_at": utc_now(),
                    "previous_event_hash": previous_hash,
                    "payload": sanitize_for_persistence(payload),
                }
                record["event_hash"] = hash_json(record)
                records.append(record)
                content = "".join(
                    json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                    for item in records
                )
                _atomic_write_bytes(self.ledger_path, content.encode("utf-8"))
                return record

    def _ledger_records(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        with self.ledger_path.open("r", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def _artifact_records(self, paths: Iterable[str | Path]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_path in paths:
            path = Path(raw_path).resolve()
            try:
                relative = path.relative_to(self.root).as_posix()
            except ValueError as exc:
                raise CampaignStateError(f"Research artifacts must be inside campaign root: {path}") from exc
            if relative in seen:
                continue
            seen.add(relative)
            if path.is_file():
                if path.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
                    reference = self.artifact_store.read_reference(path)
                    # Read once here so a checkpoint can never seal a dangling
                    # or corrupt descriptor.
                    self.artifact_store.get_json(reference)
                    records.append(
                        {
                            "path": relative,
                            "kind": "artifact_ref",
                            "sha256": hash_file(path),
                            "size_bytes": path.stat().st_size,
                            "content_sha256": reference["content_sha256"],
                            "storage_sha256": reference["storage_sha256"],
                            "uncompressed_size": reference["uncompressed_size"],
                            "compressed_size": reference["compressed_size"],
                            "blob_path": reference["blob_path"],
                        }
                    )
                else:
                    records.append(
                        {
                            "path": relative,
                            "kind": "file",
                            "sha256": hash_file(path),
                            "size_bytes": path.stat().st_size,
                        }
                    )
            elif path.is_dir():
                entries = _tree_entries(path)
                records.append(
                    {
                        "path": relative,
                        "kind": "directory",
                        "sha256": hash_json(entries),
                        "file_count": len(entries),
                        "entries": entries,
                    }
                )
            else:
                raise FileNotFoundError(path)
        return sorted(records, key=lambda item: str(item["path"]))

    def _validate_artifact_record(self, artifact: Any) -> tuple[bool, str]:
        if not isinstance(artifact, Mapping):
            return False, "invalid_artifact_record"
        try:
            path = self._resolve_recorded_path(str(artifact["path"]))
        except (KeyError, CampaignIntegrityError):
            return False, "invalid_artifact_path"
        if artifact.get("kind") == "file":
            if not path.is_file():
                return False, f"artifact_missing:{artifact.get('path')}"
            if hash_file(path) != artifact.get("sha256"):
                return False, f"artifact_hash_mismatch:{artifact.get('path')}"
            if path.stat().st_size != artifact.get("size_bytes"):
                return False, f"artifact_size_mismatch:{artifact.get('path')}"
            return True, "valid"
        if artifact.get("kind") == "artifact_ref":
            if not path.is_file():
                return False, f"artifact_missing:{artifact.get('path')}"
            if not path.name.endswith(ARTIFACT_REFERENCE_SUFFIX):
                return False, f"artifact_ref_suffix_mismatch:{artifact.get('path')}"
            if hash_file(path) != artifact.get("sha256"):
                return False, f"artifact_hash_mismatch:{artifact.get('path')}"
            if path.stat().st_size != artifact.get("size_bytes"):
                return False, f"artifact_size_mismatch:{artifact.get('path')}"
            try:
                reference = self.artifact_store.read_reference(path)
                self.artifact_store.get_json(reference)
            except ArtifactStoreError as exc:
                return (
                    False,
                    f"artifact_ref_invalid:{artifact.get('path')}:"
                    f"{type(exc).__name__}",
                )
            for field in (
                "content_sha256",
                "storage_sha256",
                "uncompressed_size",
                "compressed_size",
                "blob_path",
            ):
                if artifact.get(field) != reference.get(field):
                    return (
                        False,
                        f"artifact_ref_metadata_mismatch:{artifact.get('path')}:{field}",
                    )
            return True, "valid"
        if artifact.get("kind") == "directory":
            if not path.is_dir():
                return False, f"artifact_missing:{artifact.get('path')}"
            entries = _tree_entries(path)
            if hash_json(entries) != artifact.get("sha256"):
                return False, f"artifact_hash_mismatch:{artifact.get('path')}"
            for reference_path in sorted(path.rglob(f"*{ARTIFACT_REFERENCE_SUFFIX}")):
                try:
                    reference = self.artifact_store.read_reference(reference_path)
                    self.artifact_store.get_json(reference)
                except ArtifactStoreError as exc:
                    nested = reference_path.relative_to(path).as_posix()
                    return (
                        False,
                        f"nested_artifact_ref_invalid:{artifact.get('path')}/"
                        f"{nested}:{type(exc).__name__}",
                    )
            return True, "valid"
        return False, "invalid_artifact_kind"

    def _resolve_recorded_path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise CampaignIntegrityError(f"Recorded path escapes campaign root: {relative}") from exc
        return path

    def _campaign_local_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        resolved = path.resolve() if path.is_absolute() else (self.root / path).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise CampaignStateError(
                f"Research artifacts must be inside campaign root: {resolved}"
            ) from exc
        return resolved

    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def _case_path(self, case_id: str) -> Path:
        if not _CASE_ID_PATTERN.fullmatch(case_id):
            raise CampaignError(f"Invalid case_id: {case_id!r}")
        return self.cases_dir / f"{case_id}.json"

    def _load_case_state(self, case_id: str) -> dict[str, Any]:
        path = self._case_path(case_id)
        if not path.is_file():
            raise KeyError(case_id)
        return _read_json(path)

    def _require_attempt(self, case_id: str, attempt_id: str) -> dict[str, Any]:
        path = self.attempts_dir / case_id / attempt_id / "attempt.json"
        if not path.is_file():
            raise CampaignStateError(f"Unknown attempt: {case_id}/{attempt_id}")
        return _read_json(path)

    def _require_running_attempt(self, case_id: str, attempt_id: str) -> dict[str, Any]:
        attempt = self._require_attempt(case_id, attempt_id)
        state = self._load_case_state(case_id)
        if state.get("status") != "running" or state.get("current_attempt_id") != attempt_id:
            raise CampaignStateError(f"Attempt is not current/running: {case_id}/{attempt_id}")
        result_path = self.attempts_dir / case_id / attempt_id / "result.json"
        if result_path.exists():
            raise CampaignStateError(f"Attempt already has terminal result: {case_id}/{attempt_id}")
        return attempt

    @staticmethod
    def _safe_stage_name(stage_name: str) -> str:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(stage_name).strip()).strip("._-")
        if not name:
            raise CampaignError("Stage name cannot be empty.")
        return name[:80]

    @staticmethod
    def _error_record(error: BaseException | str | None) -> dict[str, Any] | None:
        if error is None:
            return None
        if isinstance(error, BaseException):
            return {
                "type": type(error).__name__,
                "message": sanitize_for_persistence(str(error)),
            }
        return {"type": "Error", "message": sanitize_for_persistence(str(error))}

    @staticmethod
    def _elapsed_since(timestamp: str) -> float:
        try:
            started = datetime.fromisoformat(timestamp)
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            return round(max(0.0, (datetime.now(timezone.utc) - started).total_seconds()), 6)
        except (TypeError, ValueError):
            return 0.0

    def _set_manifest_status(self, status: str) -> None:
        manifest = self.manifest
        manifest["status"] = status
        manifest["updated_at"] = utc_now()
        _atomic_write_json(self.manifest_path, manifest)

    def _refresh_campaign_status(self) -> None:
        statuses = [self._load_case_state(case_id).get("status") for case_id in self.case_ids()]
        if statuses and all(status == "completed" for status in statuses):
            status = "completed"
        elif any(status == "running" for status in statuses):
            status = "running"
        elif any(status == "failed" for status in statuses):
            status = "failed"
        else:
            status = "created"
        self._set_manifest_status(status)
