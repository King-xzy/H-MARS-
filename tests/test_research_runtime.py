"""Tests for formal experiment solver-runtime preflight evidence."""

import pytest

from hmars.monitoring import research_runtime


def test_runtime_preflight_records_interpreter_and_ortools() -> None:
    """The project test environment must expose auditable CP-SAT metadata."""

    evidence = research_runtime.require_ortools_runtime()

    assert evidence["python_executable"]
    assert evidence["project_venv_interpreter"] is True
    assert evidence["environment_isolated"] is True
    assert evidence["python_version"]
    assert evidence["ortools_available"] is True
    assert evidence["ortools_version"]
    assert evidence["ortools_version"] == research_runtime.EXPECTED_ORTOOLS_VERSION
    assert evidence["ortools_version_matches"] is True
    assert evidence["cp_sat_smoke_success"] is True
    assert evidence["distribution_mismatches"] == []
    assert evidence["runtime_contract_fingerprint"]


def test_runtime_preflight_fails_before_case_claim_when_ortools_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong interpreter should produce the original dependency error."""

    monkeypatch.setattr(research_runtime.importlib.util, "find_spec", lambda name: None)

    with pytest.raises(
        research_runtime.ResearchRuntimeDependencyError,
        match="Use the project virtual environment",
    ) as error:
        research_runtime.require_ortools_runtime()

    assert "interpreter=" in str(error.value)
    assert "No module named 'ortools'" in str(error.value)


def test_runtime_preflight_rejects_non_project_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        research_runtime,
        "project_venv_executable",
        lambda: research_runtime.Path("C:/different/.venv/Scripts/python.exe"),
    )

    with pytest.raises(
        research_runtime.ResearchRuntimeDependencyError,
        match="wrong_interpreter",
    ):
        research_runtime.require_ortools_runtime()


def test_runtime_preflight_rejects_unpinned_ortools_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = research_runtime.inspect_research_runtime()
    evidence.update(
        {
            "project_venv_interpreter": True,
            "ortools_available": True,
            "ortools_version": "9.99.0",
            "ortools_version_matches": False,
        }
    )
    monkeypatch.setattr(research_runtime, "inspect_research_runtime", lambda: evidence)

    with pytest.raises(
        research_runtime.ResearchRuntimeDependencyError,
        match="ortools_version_mismatch",
    ):
        research_runtime.require_ortools_runtime()


def test_runtime_preflight_rejects_non_isolated_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = research_runtime.inspect_research_runtime()
    evidence.update(
        {
            "project_venv_interpreter": True,
            "virtual_environment_active": True,
            "environment_isolated": False,
            "include_system_site_packages": True,
        }
    )
    monkeypatch.setattr(research_runtime, "inspect_research_runtime", lambda: evidence)

    with pytest.raises(
        research_runtime.ResearchRuntimeDependencyError,
        match="research_environment_not_isolated",
    ):
        research_runtime.require_ortools_runtime()


def test_runtime_preflight_rejects_cp_sat_smoke_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = research_runtime.inspect_research_runtime()
    evidence.update(
        {
            "project_venv_interpreter": True,
            "environment_isolated": True,
            "virtual_environment_active": True,
            "ortools_available": True,
            "ortools_version_matches": True,
            "cp_sat_smoke_success": False,
            "cp_sat_smoke_status": "MODEL_INVALID",
        }
    )
    monkeypatch.setattr(research_runtime, "inspect_research_runtime", lambda: evidence)

    with pytest.raises(
        research_runtime.ResearchRuntimeDependencyError,
        match="cp_sat_smoke_failed",
    ):
        research_runtime.require_ortools_runtime()
