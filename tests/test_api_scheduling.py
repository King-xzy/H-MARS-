"""Tests for scheduling API routes."""

from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.api.dependencies import get_run_store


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


def test_scheduling_run_returns_summary_and_store(monkeypatch):
    monkeypatch.setattr("hmars.api.routes.scheduling.HMARSLangGraphRunner", FakeRunner)
    client = TestClient(create_app())
    response = client.post("/api/v1/scheduling/run", json={"run_async": False})
    assert response.status_code == 200
    body = response.json()
    assert body["run_id"]
    assert body["status"] == "completed"
    assert body["best_plan_id"] == "plan_api_test"
    assert get_run_store().get(body["run_id"]) is not None
