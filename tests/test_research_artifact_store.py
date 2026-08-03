from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hmars.monitoring.research_artifact_store import (
    ARTIFACT_ENCODING,
    ARTIFACT_REF_SCHEMA,
    ARTIFACT_REF_VERSION,
    ArtifactIntegrityError,
    ArtifactMissingError,
    InvalidArtifactRefError,
    ResearchArtifactStore,
    canonical_json_bytes,
    deterministic_gzip,
    read_legacy_json,
    sha256_bytes,
)


def _blob_path(root: Path, reference: dict[str, object]) -> Path:
    return root / str(reference["blob_path"])


def test_canonical_json_bytes_are_order_independent_and_utf8() -> None:
    left = {"z": [3, 2, 1], "中文": "仓储", "nested": {"b": True, "a": None}}
    right = {"nested": {"a": None, "b": True}, "中文": "仓储", "z": [3, 2, 1]}

    encoded = canonical_json_bytes(left)

    assert encoded == canonical_json_bytes(right)
    assert encoded.decode("utf-8") == '{"nested":{"a":null,"b":true},"z":[3,2,1],"中文":"仓储"}'
    with pytest.raises(ValueError):
        canonical_json_bytes({"invalid": float("nan")})


def test_gzip_is_deterministic_with_zero_mtime() -> None:
    content = canonical_json_bytes({"experiment": "A3", "seed": 17})

    first = deterministic_gzip(content)
    second = deterministic_gzip(content)

    assert first == second
    assert first[4:8] == b"\x00\x00\x00\x00"
    assert gzip.decompress(first) == content


def test_put_get_round_trip_and_descriptor_contract(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    value = {"run_id": "r-001", "metrics": {"score": 0.9053}, "events": []}

    reference = store.put_json(value)

    assert reference == {
        "schema": ARTIFACT_REF_SCHEMA,
        "version": ARTIFACT_REF_VERSION,
        "content_sha256": sha256_bytes(canonical_json_bytes(value)),
        "storage_sha256": reference["storage_sha256"],
        "encoding": ARTIFACT_ENCODING,
        "uncompressed_size": len(canonical_json_bytes(value)),
        "compressed_size": reference["compressed_size"],
        "blob_path": (
            f"blobs/sha256/{reference['content_sha256'][:2]}/"
            f"{reference['content_sha256']}.json.gz"
        ),
    }
    assert sha256_bytes(_blob_path(store.root, reference).read_bytes()) == reference["storage_sha256"]
    assert store.get_json(reference) == value


def test_identical_content_deduplicates_to_one_blob(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")

    first = store.put_json({"b": 2, "a": 1})
    second = store.put_json({"a": 1, "b": 2})

    assert first == second
    assert list((store.root / "blobs").rglob("*.json.gz")) == [_blob_path(store.root, first)]


@pytest.mark.parametrize("mutation", [b"truncated", b"wrong compressed payload"])
def test_storage_tampering_fails_closed(tmp_path: Path, mutation: bytes) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference = store.put_json({"result": "verified", "value": 42})
    blob_path = _blob_path(store.root, reference)
    blob_path.write_bytes(mutation)

    with pytest.raises(ArtifactIntegrityError):
        store.get_json(reference)
    # Re-putting immutable content must detect corruption, not repair it.
    with pytest.raises(ArtifactIntegrityError):
        store.put_json({"result": "verified", "value": 42})


def test_content_hash_is_verified_after_valid_gzip_storage(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference = store.put_json({"result": "original"})
    replacement = deterministic_gzip(canonical_json_bytes({"result": "different"}))
    _blob_path(store.root, reference).write_bytes(replacement)
    forged_reference = dict(reference)
    forged_reference["storage_sha256"] = sha256_bytes(replacement)
    forged_reference["compressed_size"] = len(replacement)
    forged_reference["uncompressed_size"] = len(gzip.decompress(replacement))

    with pytest.raises(ArtifactIntegrityError, match="content SHA-256"):
        store.get_json(forged_reference)


def test_noncanonical_json_blob_is_rejected_even_when_hashes_match(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    noncanonical = b'{"b": 2, "a": 1}'
    compressed = deterministic_gzip(noncanonical)
    content_hash = sha256_bytes(noncanonical)
    reference = {
        "schema": ARTIFACT_REF_SCHEMA,
        "version": ARTIFACT_REF_VERSION,
        "content_sha256": content_hash,
        "storage_sha256": sha256_bytes(compressed),
        "encoding": ARTIFACT_ENCODING,
        "uncompressed_size": len(noncanonical),
        "compressed_size": len(compressed),
        "blob_path": f"blobs/sha256/{content_hash[:2]}/{content_hash}.json.gz",
    }
    blob_path = _blob_path(store.root, reference)
    blob_path.parent.mkdir(parents=True)
    blob_path.write_bytes(compressed)

    with pytest.raises(ArtifactIntegrityError, match="not canonical JSON"):
        store.get_json(reference)


def test_missing_blob_and_reference_report_explicit_errors(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference = store.put_json({"run": "missing-after-write"})
    _blob_path(store.root, reference).unlink()

    with pytest.raises(ArtifactMissingError, match="blob does not exist"):
        store.get_json(reference)
    with pytest.raises(ArtifactMissingError, match="reference does not exist"):
        store.read_reference(tmp_path / "not-present.ref.json")


def test_descriptor_schema_is_strict_and_cannot_redirect_blob_path(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference = store.put_json({"safe": True})

    with_extra = {**reference, "fallback_path": "legacy.json"}
    with pytest.raises(InvalidArtifactRefError, match="unexpected"):
        store.get_json(with_extra)

    missing_field = dict(reference)
    missing_field.pop("storage_sha256")
    with pytest.raises(InvalidArtifactRefError, match="missing"):
        store.get_json(missing_field)

    redirected = dict(reference)
    redirected["blob_path"] = "../legacy.json"
    with pytest.raises(InvalidArtifactRefError, match="canonical path"):
        store.get_json(redirected)

    uppercase_hash = dict(reference)
    uppercase_hash["storage_sha256"] = str(reference["storage_sha256"]).upper()
    with pytest.raises(InvalidArtifactRefError, match="lowercase SHA-256"):
        store.get_json(uppercase_hash)


def test_reference_files_round_trip_atomically(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference = store.put_json({"case_id": "D5-S017"})
    reference_path = tmp_path / "records" / "result.artifact-ref.json"

    store.write_reference(reference_path, reference, overwrite=False)

    assert reference_path.read_bytes() == canonical_json_bytes(reference)
    assert store.read_reference(reference_path) == reference
    assert store.read_artifact(reference_path=reference_path) == {"case_id": "D5-S017"}
    with pytest.raises(FileExistsError):
        store.write_reference(reference_path, reference, overwrite=False)
    assert not list(reference_path.parent.glob("*.tmp"))


def test_concurrent_identical_writers_publish_one_complete_blob(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    value = {
        "case_id": "concurrent-case",
        "observations": list(range(2_000)),
        "nested": {"score": 0.8123, "feasible": True},
    }

    with ThreadPoolExecutor(max_workers=16) as pool:
        references = list(pool.map(lambda _: store.put_json(value), range(64)))

    assert all(reference == references[0] for reference in references)
    blobs = list((store.root / "blobs").rglob("*.json.gz"))
    assert blobs == [_blob_path(store.root, references[0])]
    assert store.get_json(references[0]) == value
    assert not list(store.root.rglob("*.tmp"))
    assert not list(store.root.rglob("*.publish.lock"))


def test_legacy_and_reference_reads_are_explicitly_separate(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    legacy_path = tmp_path / "legacy" / "result.json"
    legacy_path.parent.mkdir()
    legacy_path.write_text(json.dumps({"source": "legacy"}), encoding="utf-8")
    reference = store.put_json({"source": "cas"})
    reference_path = tmp_path / "result.artifact-ref.json"
    store.write_reference(reference_path, reference)

    assert store.read_artifact(legacy_path=legacy_path) == {"source": "legacy"}
    assert read_legacy_json(legacy_path) == {"source": "legacy"}
    assert store.read_artifact(reference_path=reference_path) == {"source": "cas"}
    with pytest.raises(ValueError, match="exactly one"):
        store.read_artifact(reference_path=reference_path, legacy_path=legacy_path)
    with pytest.raises(ValueError, match="exactly one"):
        store.read_artifact()


def test_broken_reference_never_falls_back_to_available_legacy_json(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    legacy_path = tmp_path / "result.json"
    legacy_path.write_text('{"source":"legacy"}', encoding="utf-8")
    reference = store.put_json({"source": "cas"})
    reference_path = tmp_path / "result.artifact-ref.json"
    store.write_reference(reference_path, reference)
    _blob_path(store.root, reference).unlink()

    with pytest.raises(ArtifactMissingError):
        store.read_artifact(reference_path=reference_path)
    # The legacy artifact remains readable only through an explicit legacy call.
    assert store.read_artifact(legacy_path=legacy_path) == {"source": "legacy"}


def test_malformed_reference_file_is_not_treated_as_legacy_json(tmp_path: Path) -> None:
    store = ResearchArtifactStore(tmp_path / "cas")
    reference_path = tmp_path / "result.artifact-ref.json"
    reference_path.write_text('{"ordinary":"json"}', encoding="utf-8")

    with pytest.raises(InvalidArtifactRefError):
        store.read_artifact(reference_path=reference_path)

