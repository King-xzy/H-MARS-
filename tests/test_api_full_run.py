"""Tests for full-run API route."""

from types import SimpleNamespace
import time

from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.api.dependencies import get_run_store


def _wait_for_run(client: TestClient, run_id: str) -> dict:
    deadline = time.time() + 5
    while time.time() < deadline:
        record = client.get(f"/api/v1/runs/{run_id}").json()
        if record["status"] in {"COMPLETED", "FAILED"}:
            return record
        time.sleep(0.01)
    raise AssertionError(f"run did not complete: {run_id}")


class FakeRunner:
    """Fast fake LangGraph runner."""

    def __init__(self, data_dir: str, user_goal: str, use_real_llm_if_available: bool = True):
        self.data_dir = data_dir
        self.user_goal = user_goal
        self.use_real_llm_if_available = use_real_llm_if_available

    def run(self):
        return {
            "best_plan": {
                "plan_id": "plan_api_test",
                "strategy_name": "test",
                "assignments": [],
                "total_score": 0.7,
                "metrics": {"game_total_score": 0.7},
            },
            "judge_decision": {"decision": "accept_plan"},
            "metadata": {"report_path": "outputs/reports/fake.md", "graph_trace_path": "outputs/agent_traces/fake.json"},
        }


class FakeSimulationService:
    """Fast fake simulation service."""

    def __init__(self, config=None):
        self.config = config

    def run(self, state, plan):
        return SimpleNamespace(
            simulation_id="sim_full_test",
            initial_plan_id=plan.plan_id,
            final_plan_id=plan.plan_id,
            metrics={"completed_task_count": 2, "failed_task_count": 0, "completion_rate": 1.0, "total_replan_count": 0},
            injected_events=[],
            report="full simulation report",
        )


def test_full_run_with_simulation(monkeypatch):
    monkeypatch.setattr("hmars.api.routes.full_run.HMARSLangGraphRunner", FakeRunner)
    monkeypatch.setattr("hmars.api.routes.full_run.SimulationService", FakeSimulationService)
    monkeypatch.setattr("hmars.api.routes.full_run.save_simulation_result", lambda result: "outputs/schedules/full.json")
    monkeypatch.setattr("hmars.api.routes.full_run.save_simulation_report", lambda report: "outputs/reports/full.md")
    response = TestClient(create_app()).post("/api/v1/full-run", json={"run_simulation": True})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "CREATED"
    record = _wait_for_run(TestClient(create_app()), body["run_id"])
    assert record["result_summary"]["scheduling"]["best_plan_id"] == "plan_api_test"
    assert record["result_summary"]["simulation"]["simulation_id"] == "sim_full_test"
    assert get_run_store().get(body["run_id"]).status == "COMPLETED"
    assert "total_time" in record["performance_report"]


def test_full_run_without_simulation(monkeypatch):
    monkeypatch.setattr("hmars.api.routes.full_run.HMARSLangGraphRunner", FakeRunner)
    response = TestClient(create_app()).post("/api/v1/full-run", json={"run_simulation": False})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "CREATED"
    record = _wait_for_run(TestClient(create_app()), body["run_id"])
    assert record["result_summary"]["scheduling"]["best_plan_id"] == "plan_api_test"
    assert record["result_summary"]["simulation"] == {}


def test_full_run_submission_does_not_wait_for_workflow(monkeypatch):
    class SlowRunner(FakeRunner):
        def run(self):
            time.sleep(0.25)
            return super().run()

    monkeypatch.setattr("hmars.api.routes.full_run.HMARSLangGraphRunner", SlowRunner)
    started = time.perf_counter()
    response = TestClient(create_app()).post("/api/v1/full-run", json={"run_simulation": False})
    elapsed = time.perf_counter() - started
    assert response.status_code == 200
    assert response.json()["status"] == "CREATED"
    assert elapsed < 0.20
    _wait_for_run(TestClient(create_app()), response.json()["run_id"])
