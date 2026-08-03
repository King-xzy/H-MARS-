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
_CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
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
    if not commit:
        raise CampaignError("Git returned an empty commit identifier.")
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
        self.evidence_snapshot_path = self.root / "evidence_snapshot.json"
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
        metadata: Mapping[str, Any] | None = None,
    ) -> "ResearchCampaign":
        """Create a new campaign without overwriting an existing directory."""

        root_path = Path(root).resolve()
        if root_path.exists() and any(root_path.iterdir()):
            raise FileExistsError(f"Campaign directory is not empty: {root_path}")
        root_path.mkdir(parents=True, exist_ok=True)
        for name in (
            "cases",
            "attempts",
            "checkpoints",
            "checksums",
            "artifact_store",
        ):
            (root_path / name).mkdir(parents=True, exist_ok=True)

        sanitized_config = sanitize_for_persistence(config)
        sanitized_metadata = sanitize_for_persistence(metadata or {})
        config_hash = hash_json(sanitized_config)
        data_hash = hash_paths(data_paths)
        resolved_commit = git_commit or _current_git_commit(Path(repo_root or Path.cwd()).resolve())
        registered_cases = cls._normalize_cases(cases)
        matrix = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": campaign_id,
            "cases": registered_cases,
        }
        matrix_hash = hash_json(matrix)
        created_at = utc_now()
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
                "evidence_snapshot": "evidence_snapshot.json",
                "artifact_store": "artifact_store",
            },
            "artifact_storage": {
                "version": ARTIFACT_STORAGE_VERSION,
                "encoding": "gzip+canonical-json",
                "json_threshold_bytes": DEFAULT_CAS_JSON_THRESHOLD_BYTES,
                "reference_suffix": ARTIFACT_REFERENCE_SUFFIX,
            },
            "credential_policy": "Credential values are redacted and must never be persisted.",
        }
        _atomic_write_json(root_path / "campaign_manifest.json", manifest, overwrite=False)
        _atomic_write_json(root_path / "matrix.json", matrix, overwrite=False)
        _atomic_write_bytes(root_path / "ledger.jsonl", b"", overwrite=False)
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
        current_commit = git_commit or _current_git_commit(Path(repo_root or Path.cwd()).resolve())
        checks = {
            "git_commit": current_commit == manifest.get("git_commit"),
            "config_hash": hash_json(sanitize_for_persistence(config)) == manifest.get("config_hash"),
            "data_hash": hash_paths(data_paths) == manifest.get("data_hash"),
            "matrix_hash": hash_json(_read_json(self.matrix_path)) == manifest.get("matrix_hash"),
            "ledger_chain": self.verify_ledger(),
        }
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
                self._append_ledger(
                    "attempt_abandoned",
                    {"case_id": case_id, "attempt_id": previous_attempt},
                )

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
            _atomic_write_json(attempt_dir / "attempt.json", attempt_record, overwrite=False)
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
            _atomic_write_json(
                self.attempts_dir / case_id / attempt_id / "result.json",
                terminal,
                overwrite=False,
            )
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
            _atomic_write_json(
                self.attempts_dir / case_id / attempt_id / "result.json",
                terminal,
                overwrite=False,
            )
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
                },
            )
            self._refresh_campaign_status()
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

    def rebuild_summary(self) -> dict[str, Any]:
        """Rebuild summary solely from registered case states and valid evidence."""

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
        if not self.verify_ledger():
            raise CampaignIntegrityError("Cannot freeze evidence: ledger hash chain is invalid.")
        ledger_records = self._ledger_records()
        source_checksums = {
            "matrix.json": hash_file(self.matrix_path),
        }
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
        snapshot = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.manifest["campaign_id"],
            "frozen_at": utc_now(),
            "status": "frozen",
            "git_commit": self.manifest["git_commit"],
            "config_hash": self.manifest["config_hash"],
            "data_hash": self.manifest["data_hash"],
            "matrix_hash": self.manifest["matrix_hash"],
            "ledger_chain_head": ledger_records[-1]["event_hash"] if ledger_records else None,
            "ledger_sequence": ledger_records[-1]["sequence"] if ledger_records else 0,
            "source_checksums": source_checksums,
            "terminal_checksums": terminal_checksums,
            "summary_hash": hash_json(summary),
            "summary": summary,
            "flow_policy": (
                "All registered completed and failed terminal cases are frozen; "
                "failure/timeout cases remain in analysis denominators."
            ),
        }
        _atomic_write_json(self.evidence_snapshot_path, snapshot, overwrite=False)
        sidecar = {
            "artifact": "evidence_snapshot.json",
            "sha256": hash_file(self.evidence_snapshot_path),
            "frozen_at": snapshot["frozen_at"],
        }
        _atomic_write_json(self.checksums_dir / "evidence_snapshot.sha256.json", sidecar, overwrite=False)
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
        for relative in ("matrix.json",):
            expected = sources.get(relative)
            if not expected or hash_file(self.root / relative) != expected:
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
