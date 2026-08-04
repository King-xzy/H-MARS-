"""Fail-closed runtime evidence for reproducible solver experiments."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import hashlib
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any


EXPECTED_ORTOOLS_VERSION = "9.15.6755"
RUNTIME_CONTRACT_SCHEMA_VERSION = "hmars.research-runtime.v1"
RESEARCH_LOCK_FILE = "requirements-research.lock"


def project_venv_executable() -> Path:
    """Return the interpreter path required for formal project experiments."""

    repository_root = Path(__file__).resolve().parents[3]
    relative = (
        Path(".venv-research") / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else Path(".venv-research") / "bin" / "python"
    )
    return (repository_root / relative).resolve()


def _same_path(left: str | Path, right: str | Path) -> bool:
    """Compare interpreter paths without relying on the target being openable."""

    left_text = str(Path(left).resolve())
    right_text = str(Path(right).resolve())
    if sys.platform == "win32":
        return left_text.casefold() == right_text.casefold()
    return left_text == right_text


class ResearchRuntimeDependencyError(RuntimeError):
    """Raised before an experiment claim when a required solver is unavailable."""


def inspect_research_runtime() -> dict[str, Any]:
    """Return auditable interpreter and OR-Tools capability metadata."""

    executable = str(Path(sys.executable).resolve())
    expected_executable = str(project_venv_executable())
    repository_root = Path(__file__).resolve().parents[3]
    pyvenv_path = Path(sys.prefix) / "pyvenv.cfg"
    include_system_site_packages = _include_system_site_packages(pyvenv_path)
    lock_path = repository_root / RESEARCH_LOCK_FILE
    lock_sha256 = _sha256_file(lock_path)
    locked_versions = _locked_distributions(lock_path)
    installed_versions, distribution_mismatches = _installed_distribution_versions(
        locked_versions
    )
    info: dict[str, Any] = {
        "runtime_contract_schema": RUNTIME_CONTRACT_SCHEMA_VERSION,
        "python_executable": executable,
        "expected_python_executable": expected_executable,
        "project_venv_interpreter": _same_path(executable, expected_executable),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_prefix": str(Path(sys.prefix).resolve()),
        "python_base_prefix": str(Path(sys.base_prefix).resolve()),
        "virtual_environment_active": sys.prefix != sys.base_prefix,
        "pyvenv_cfg_path": str(pyvenv_path.resolve()),
        "include_system_site_packages": include_system_site_packages,
        "environment_isolated": include_system_site_packages is False,
        "requirements_lock_path": str(lock_path.resolve()),
        "requirements_lock_sha256": lock_sha256,
        "locked_distribution_count": len(locked_versions),
        "installed_distributions": installed_versions,
        "distribution_mismatches": distribution_mismatches,
        "ortools_available": False,
        "ortools_version": None,
        "expected_ortools_version": EXPECTED_ORTOOLS_VERSION,
        "ortools_version_matches": False,
        "cp_sat_smoke_status": None,
        "cp_sat_smoke_value": None,
        "cp_sat_smoke_success": False,
        "ortools_error": None,
    }
    try:
        if importlib.util.find_spec("ortools") is None:
            raise ModuleNotFoundError("No module named 'ortools'")
        module = importlib.import_module("ortools")
        info["ortools_available"] = True
        info["ortools_version"] = str(getattr(module, "__version__", "unknown"))
        info["ortools_version_matches"] = (
            info["ortools_version"] == EXPECTED_ORTOOLS_VERSION
        )
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        variable = model.NewBoolVar("runtime_probe")
        model.Maximize(variable)
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        info["cp_sat_smoke_status"] = solver.StatusName(status)
        info["cp_sat_smoke_value"] = int(solver.Value(variable))
        info["cp_sat_smoke_success"] = bool(
            status == cp_model.OPTIMAL and solver.Value(variable) == 1
        )
    except Exception as exc:  # pragma: no cover - exact import failures are environment-specific
        info["ortools_error"] = f"{type(exc).__name__}: {exc}"
    contract = {
        "schema": RUNTIME_CONTRACT_SCHEMA_VERSION,
        "python_version": info["python_version"],
        "python_implementation": info["python_implementation"],
        "environment_name": ".venv-research",
        "include_system_site_packages": info["include_system_site_packages"],
        "requirements_lock_sha256": lock_sha256,
        "installed_distributions": installed_versions,
        "ortools_version": info["ortools_version"],
        "cp_sat_smoke_status": info["cp_sat_smoke_status"],
    }
    info["runtime_contract"] = contract
    info["runtime_contract_fingerprint"] = hashlib.sha256(
        json.dumps(
            contract,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return info


def require_ortools_runtime() -> dict[str, Any]:
    """Return runtime evidence or fail before a strict CP-SAT case is claimed."""

    info = inspect_research_runtime()
    failures: list[str] = []
    if not info["project_venv_interpreter"]:
        failures.append(
            "wrong_interpreter:"
            f"expected={info['expected_python_executable']}:"
            f"interpreter={info['python_executable']}"
        )
    if not info["virtual_environment_active"]:
        failures.append("virtual_environment_inactive")
    if not info["environment_isolated"]:
        failures.append(
            "research_environment_not_isolated:"
            f"include_system_site_packages={info['include_system_site_packages']}"
        )
    if not info["requirements_lock_sha256"]:
        failures.append("research_lock_missing_or_unreadable")
    if info["distribution_mismatches"]:
        failures.append(
            "research_lock_distribution_mismatch:"
            + ",".join(info["distribution_mismatches"])
        )
    if not info["ortools_available"]:
        failures.append(f"ortools_unavailable:{info['ortools_error']}")
    elif not info["ortools_version_matches"]:
        failures.append(
            "ortools_version_mismatch:"
            f"expected={EXPECTED_ORTOOLS_VERSION}:"
            f"actual={info['ortools_version']}"
        )
    elif not info["cp_sat_smoke_success"]:
        failures.append(
            "cp_sat_smoke_failed:"
            f"status={info['cp_sat_smoke_status']}:"
            f"error={info['ortools_error']}"
        )
    if not failures:
        return info
    raise ResearchRuntimeDependencyError(
        "Strict research scheduling requires the pinned project runtime before "
        "a case attempt is claimed. "
        f"interpreter={info['python_executable']}; "
        f"{' | '.join(failures)}. Use the project virtual environment."
    )


def _include_system_site_packages(path: Path) -> bool | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip().casefold() == "include-system-site-packages":
            return value.strip().casefold() == "true"
    return None


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_distributions(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    locked: dict[str, str] = {}
    pattern = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;]+)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line.strip())
        if match:
            locked[match.group(1)] = match.group(2)
    return dict(sorted(locked.items(), key=lambda item: item[0].casefold()))


def _installed_distribution_versions(
    locked: dict[str, str],
) -> tuple[dict[str, str | None], list[str]]:
    installed: dict[str, str | None] = {}
    mismatches: list[str] = []
    for name, expected in locked.items():
        try:
            actual: str | None = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        installed[name] = actual
        if actual != expected:
            mismatches.append(f"{name}:expected={expected}:actual={actual}")
    return installed, mismatches
