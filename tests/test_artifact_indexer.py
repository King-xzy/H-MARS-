"""Tests for ArtifactIndexer."""

import json

from hmars.monitoring.artifact_indexer import ArtifactIndexer


def test_artifact_indexer_build_and_save(tmp_path):
    outputs = tmp_path / "outputs"
    (outputs / "reports").mkdir(parents=True)
    (outputs / "reports" / "r.md").write_text("# R", encoding="utf-8")
    indexer = ArtifactIndexer(str(outputs))
    index = indexer.build_index()
    assert "artifact_counts" in index
    path = indexer.save_index(str(outputs / "metrics" / "artifact_index.json"))
    assert json.loads((outputs / "metrics" / "artifact_index.json").read_text(encoding="utf-8"))
    assert path.endswith("artifact_index.json")


def test_find_latest_unknown_type_returns_none(tmp_path):
    assert ArtifactIndexer(str(tmp_path)).find_latest("unknown") is None
