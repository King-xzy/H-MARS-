"""Tests for FinalValidator."""

from hmars.monitoring.final_validator import FinalValidator


def test_final_validator_run_validation():
    result = FinalValidator().run_validation(run_workflow=False)
    assert result["overall_status"] in {"ok", "warning", "failed"}
    assert result["checks"]


def test_final_validator_structure_and_imports():
    validator = FinalValidator()
    structure = validator.validate_project_structure()
    assert "checks" in structure
    assert validator.validate_api_app()["ok"] is True
    assert validator.validate_dashboard_import()["ok"] is True
