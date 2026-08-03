"""Content-addressed storage for immutable research JSON artifacts.

The store deliberately separates two read paths:

* an :class:`ArtifactRef`-like descriptor whose blob is verified fail-closed;
* an explicitly selected legacy plain-JSON path.

Callers must choose one path.  A missing or corrupt reference is therefore
never hidden by silently reading a legacy artifact with a similar name.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, TypedDict


ARTIFACT_REF_SCHEMA = "hmars.research-artifact-ref"
ARTIFACT_REF_VERSION = 1
ARTIFACT_ENCODING = "gzip+canonical-json"
GZIP_COMPRESS_LEVEL = 6

_REF_KEYS = frozenset(
    {
        "schema",
        "version",
        "content_sha256",
        "storage_sha256",
        "encoding",
        "uncompressed_size",
        "compressed_size",
        "blob_path",
    }
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ArtifactStoreError(RuntimeError):
    """Base class for research artifact storage failures."""


class InvalidArtifactRefError(ArtifactStoreError, ValueError):
    """Raised when a reference descriptor violates its schema."""


class ArtifactMissingError(ArtifactStoreError, FileNotFoundError):
    """Raised when a referenced descriptor or blob does not exist."""


class ArtifactIntegrityError(ArtifactStoreError):
    """Raised when stored bytes do not match their immutable descriptor."""


class ArtifactRef(TypedDict):
    """Portable JSON descriptor for one immutable CAS blob."""

    schema: str
    version: int
    content_sha256: str
    storage_sha256: str
    encoding: str
    uncompressed_size: int
    compressed_size: int
    blob_path: str


def canonical_json_bytes(value: Any) -> bytes:
    """Return the unique UTF-8 JSON representation used for content hashes."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase SHA-256 digest of *value*."""

    return hashlib.sha256(value).hexdigest()


def deterministic_gzip(value: bytes) -> bytes:
    """Compress bytes reproducibly (level 6 and an all-zero gzip mtime)."""

    return gzip.compress(value, compresslevel=GZIP_COMPRESS_LEVEL, mtime=0)


def read_legacy_json(path: str | Path) -> Any:
    """Read a legacy plain JSON artifact selected explicitly by its caller."""

    legacy_path = Path(path)
    try:
        raw = legacy_path.read_bytes()
    except FileNotFoundError as exc:
        raise ArtifactMissingError(f"Legacy artifact does not exist: {legacy_path}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"Legacy artifact is not valid UTF-8 JSON: {legacy_path}") from exc


class ResearchArtifactStore:
    """Immutable canonical-JSON artifact store rooted at one directory.

    Blobs are addressed by the SHA-256 digest of their uncompressed canonical
    JSON bytes.  Concurrent writers publish via a same-filesystem hard link,
    so readers can observe either no blob or a complete blob, never a partial
    one.  An existing blob is verified rather than overwritten.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.blobs_root = self.root / "blobs" / "sha256"

    def put_json(self, value: Any) -> ArtifactRef:
        """Store *value* once and return its portable reference descriptor."""

        content = canonical_json_bytes(value)
        content_sha256 = sha256_bytes(content)
        compressed = deterministic_gzip(content)
        storage_sha256 = sha256_bytes(compressed)
        relative_blob_path = self._relative_blob_path(content_sha256)
        descriptor: ArtifactRef = {
            "schema": ARTIFACT_REF_SCHEMA,
            "version": ARTIFACT_REF_VERSION,
            "content_sha256": content_sha256,
            "storage_sha256": storage_sha256,
            "encoding": ARTIFACT_ENCODING,
            "uncompressed_size": len(content),
            "compressed_size": len(compressed),
            "blob_path": relative_blob_path,
        }
        blob_path = self.root / Path(relative_blob_path)
        self._publish_blob(blob_path, compressed, descriptor)
        return descriptor

    # A conventional CAS alias for callers that prefer store/load terminology.
    store_json = put_json

    def get_json(self, reference: Mapping[str, Any]) -> Any:
        """Load and strictly verify a referenced canonical JSON artifact."""

        descriptor = self.validate_reference(reference)
        blob_path = self._resolve_blob_path(descriptor["blob_path"])
        try:
            compressed = blob_path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactMissingError(f"Referenced artifact blob does not exist: {blob_path}") from exc
        self._verify_storage_bytes(compressed, descriptor, blob_path)
        return self._decode_and_verify_content(compressed, descriptor, blob_path)

    # A conventional CAS alias for callers that prefer store/load terminology.
    load_json = get_json

    def write_reference(
        self,
        path: str | Path,
        reference: Mapping[str, Any],
        *,
        overwrite: bool = True,
    ) -> Path:
        """Atomically persist a validated descriptor as canonical JSON."""

        descriptor = self.validate_reference(reference)
        destination = Path(path)
        _atomic_publish(destination, canonical_json_bytes(descriptor), overwrite=overwrite)
        return destination

    def read_reference(self, path: str | Path) -> ArtifactRef:
        """Read and validate a reference descriptor without loading its blob."""

        reference_path = Path(path)
        try:
            raw = reference_path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactMissingError(f"Artifact reference does not exist: {reference_path}") from exc
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidArtifactRefError(
                f"Artifact reference is not valid UTF-8 JSON: {reference_path}"
            ) from exc
        if not isinstance(value, Mapping):
            raise InvalidArtifactRefError("Artifact reference must be a JSON object")
        return self.validate_reference(value)

    def read_artifact(
        self,
        *,
        reference_path: str | Path | None = None,
        legacy_path: str | Path | None = None,
    ) -> Any:
        """Read exactly one explicit storage format.

        Passing both paths is rejected rather than interpreted as a fallback
        chain.  When ``reference_path`` is selected, every reference/blob error
        propagates even if a usable legacy artifact happens to exist.
        """

        selected_count = int(reference_path is not None) + int(legacy_path is not None)
        if selected_count != 1:
            raise ValueError("Select exactly one of reference_path or legacy_path")
        if reference_path is not None:
            return self.get_json(self.read_reference(reference_path))
        return read_legacy_json(legacy_path)  # type: ignore[arg-type]

    @classmethod
    def validate_reference(cls, reference: Mapping[str, Any]) -> ArtifactRef:
        """Return a normalized descriptor or fail on any schema deviation."""

        if not isinstance(reference, Mapping):
            raise InvalidArtifactRefError("Artifact reference must be a mapping")
        if any(not isinstance(key, str) for key in reference):
            raise InvalidArtifactRefError("Artifact reference field names must be strings")
        keys = frozenset(reference.keys())
        if keys != _REF_KEYS:
            missing = sorted(_REF_KEYS - keys)
            unexpected = sorted(keys - _REF_KEYS)
            raise InvalidArtifactRefError(
                f"Artifact reference fields do not match schema; missing={missing}, "
                f"unexpected={unexpected}"
            )
        descriptor = dict(reference)
        if descriptor["schema"] != ARTIFACT_REF_SCHEMA:
            raise InvalidArtifactRefError("Unsupported artifact reference schema")
        if type(descriptor["version"]) is not int or descriptor["version"] != ARTIFACT_REF_VERSION:
            raise InvalidArtifactRefError("Unsupported artifact reference version")
        if descriptor["encoding"] != ARTIFACT_ENCODING:
            raise InvalidArtifactRefError("Unsupported artifact encoding")
        for field in ("content_sha256", "storage_sha256"):
            digest = descriptor[field]
            if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
                raise InvalidArtifactRefError(f"{field} must be a lowercase SHA-256 digest")
        for field in ("uncompressed_size", "compressed_size"):
            size = descriptor[field]
            if type(size) is not int or size < 0:
                raise InvalidArtifactRefError(f"{field} must be a non-negative integer")
        expected_blob_path = cls._relative_blob_path(descriptor["content_sha256"])
        if descriptor["blob_path"] != expected_blob_path:
            raise InvalidArtifactRefError(
                "blob_path must be the canonical path derived from content_sha256"
            )
        return descriptor  # type: ignore[return-value]

    @staticmethod
    def _relative_blob_path(content_sha256: str) -> str:
        return f"blobs/sha256/{content_sha256[:2]}/{content_sha256}.json.gz"

    def _resolve_blob_path(self, relative_path: str) -> Path:
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts or "\\" in relative_path:
            raise InvalidArtifactRefError("blob_path must be a safe POSIX relative path")
        resolved = (self.root / Path(*pure_path.parts)).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise InvalidArtifactRefError("blob_path escapes the artifact store root") from exc
        return resolved

    def _publish_blob(
        self,
        blob_path: Path,
        compressed: bytes,
        descriptor: Mapping[str, Any],
    ) -> None:
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        if blob_path.exists():
            self._verify_existing_blob(blob_path, descriptor)
            return
        try:
            _atomic_publish(blob_path, compressed, overwrite=False)
        except FileExistsError:
            # Another writer won the race.  Its immutable bytes must be exactly
            # the same artifact; otherwise fail rather than repair/overwrite it.
            pass
        self._verify_existing_blob(blob_path, descriptor)

    def _verify_existing_blob(self, path: Path, descriptor: Mapping[str, Any]) -> None:
        try:
            compressed = path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactMissingError(f"Artifact blob disappeared during publication: {path}") from exc
        self._verify_storage_bytes(compressed, descriptor, path)
        self._decode_and_verify_content(compressed, descriptor, path)

    @staticmethod
    def _verify_storage_bytes(
        compressed: bytes,
        descriptor: Mapping[str, Any],
        path: Path,
    ) -> None:
        if len(compressed) != descriptor["compressed_size"]:
            raise ArtifactIntegrityError(f"Compressed artifact size mismatch: {path}")
        if sha256_bytes(compressed) != descriptor["storage_sha256"]:
            raise ArtifactIntegrityError(f"Compressed artifact SHA-256 mismatch: {path}")

    @staticmethod
    def _decode_and_verify_content(
        compressed: bytes,
        descriptor: Mapping[str, Any],
        path: Path,
    ) -> Any:
        try:
            content = gzip.decompress(compressed)
        except (gzip.BadGzipFile, EOFError, OSError) as exc:
            raise ArtifactIntegrityError(f"Artifact is not a valid gzip stream: {path}") from exc
        if len(content) != descriptor["uncompressed_size"]:
            raise ArtifactIntegrityError(f"Uncompressed artifact size mismatch: {path}")
        if sha256_bytes(content) != descriptor["content_sha256"]:
            raise ArtifactIntegrityError(f"Artifact content SHA-256 mismatch: {path}")
        try:
            value = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(f"Artifact content is not valid UTF-8 JSON: {path}") from exc
        try:
            canonical = canonical_json_bytes(value)
        except (TypeError, ValueError) as exc:
            raise ArtifactIntegrityError(f"Artifact content cannot be canonicalized: {path}") from exc
        if canonical != content:
            raise ArtifactIntegrityError(f"Artifact content is not canonical JSON: {path}")
        return value


def _atomic_publish(path: Path, content: bytes, *, overwrite: bool) -> None:
    """Publish complete bytes atomically using a same-directory temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary_path, path)
            return
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            raise
        except OSError:
            # Hard links can be unavailable on some filesystems.  Serialize the
            # check-and-replace fallback with a sidecar lock; the final path is
            # still created only by atomic replacement, never as a partial file.
            lock_path = path.with_name(f".{path.name}.publish.lock")
            lock_descriptor: int | None = None
            deadline = time.monotonic() + 30.0
            try:
                while lock_descriptor is None:
                    try:
                        lock_descriptor = os.open(
                            lock_path,
                            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        )
                    except FileExistsError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out publishing artifact: {path}")
                        time.sleep(0.01)
                os.close(lock_descriptor)
                lock_descriptor = None
                if path.exists():
                    raise FileExistsError(path)
                os.replace(temporary_path, path)
                return
            finally:
                if lock_descriptor is not None:
                    os.close(lock_descriptor)
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    pass
        else:
            temporary_path.unlink()
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


__all__ = [
    "ARTIFACT_ENCODING",
    "ARTIFACT_REF_SCHEMA",
    "ARTIFACT_REF_VERSION",
    "GZIP_COMPRESS_LEVEL",
    "ArtifactIntegrityError",
    "ArtifactMissingError",
    "ArtifactRef",
    "ArtifactStoreError",
    "InvalidArtifactRefError",
    "ResearchArtifactStore",
    "canonical_json_bytes",
    "deterministic_gzip",
    "read_legacy_json",
    "sha256_bytes",
]
