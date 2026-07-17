"""Tests for simulation API routes."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from hmars.api.app import create_app


PLAN = {
    "plan_id": "plan_for_sim_api",
    "strategy_name": "test",
    "assignments": [],
    "total_score": 1.0,
    "metrics": {},
}


class FakeSimulationService:
    """Fast fake simulation service."""

    def __init__(self, config=None):
        self.config = config

    def run(self, state, plan):
        return SimpleNamespace(
            simulation_id="sim_api_test",
            initial_plan_id=plan.plan_id,
            final_plan_id=plan.plan_id,
            metrics={"completed_task_count": 1, "failed_task_count": 0, "completion_rate": 1.0, "total_replan_count": 0},
            injected_events=[],
            report="simulation report",
        )


def test_simulation_run_returns_summary(monkeypatch):
    monkeypatch.setattr("hmars.api.routes.simulation.SimulationService", FakeSimulationService)
    monkeypatch.setattr("hmars.api.routes.simulation.save_simulation_result", lambda result: "outputs/schedules/fake.json")
    monkeypatch.setattr("hmars.api.routes.simulation.save_simulation_report", lambda report: "outputs/reports/fake.md")
    response = TestClient(create_app()).post(
        "/api/v1/simulation/run",
        json={"plan": PLAN, "use_latest_best_plan": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["simulation_id"] == "sim_api_test"
    assert body["completed_task_count"] == 1


def test_simulation_error_is_structured():
    response = TestClient(create_app()).post(
        "/api/v1/simulation/run",
        json={"use_latest_best_plan": False},
    )
    assert response.status_code == 500
    assert "error" in response.json()
