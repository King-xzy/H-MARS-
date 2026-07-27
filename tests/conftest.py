"""Shared pytest helpers for H-MARS tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from hmars.core.models import ScheduleAssignment, SchedulePlan


@pytest.fixture(autouse=True)
def isolate_default_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every legacy default artifact write out of the real outputs tree."""

    output_root = tmp_path / "outputs"
    monkeypatch.setenv("HMARS_OUTPUT_ROOT", str(output_root))
    return output_root


def make_game_test_plan(plan_id: str, traffic: float = 0.0, energy: float = 0.0) -> SchedulePlan:
    """Create a small SchedulePlan for game scoring tests."""

    return SchedulePlan(
        plan_id=plan_id,
        strategy_name="test",
        assignments=[
            ScheduleAssignment(task_id="task_1", order_id="order_1", robot_id="robot_1", score=0.8)
        ],
        metrics={
            "assigned_task_count": 1,
            "unassigned_task_count": 0,
            "path_planned_count": 1,
            "path_failed_count": 0,
            "total_path_distance": 10,
            "max_path_time": 10,
            "traffic_conflict_count": traffic,
            "traffic_severity_score": traffic * 2,
            "energy_risk_score": energy,
            "energy_infeasible_assignment_count": 1 if energy > 5 else 0,
            "charger_available_count": 2,
        },
    )
