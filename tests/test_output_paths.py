"""Tests for runtime-configurable artifact output paths."""

from pathlib import Path

from hmars.core.output_paths import resolve_output_path


def test_default_outputs_path_uses_configured_root(tmp_path: Path, monkeypatch) -> None:
    configured = tmp_path / "isolated"
    monkeypatch.setenv("HMARS_OUTPUT_ROOT", str(configured))

    assert resolve_output_path("outputs/schedules") == configured / "schedules"
    assert resolve_output_path("outputs") == configured


def test_explicit_output_path_is_not_rewritten(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HMARS_OUTPUT_ROOT", str(tmp_path / "isolated"))
    explicit = tmp_path / "caller-owned"

    assert resolve_output_path(explicit) == explicit
    assert resolve_output_path("caller-owned") == Path("caller-owned")
