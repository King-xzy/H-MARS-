"""Tests for API health routes."""

from fastapi.testclient import TestClient

from hmars.api.app import create_app
from hmars.llm.schemas import LLMResponse


def test_health_returns_ok():
    response = TestClient(create_app()).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_status_returns_ok():
    response = TestClient(create_app()).get("/api/v1/status")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "output_counts" in body["metadata"]


def test_llm_smoke_test_returns_structured_status(monkeypatch):
    class FakeClient:
        provider = "openai_compatible"
        model = "model-a"

        def generate(self, request):
            return LLMResponse(
                request_id=request.request_id,
                provider=self.provider,
                model=self.model,
                content="ok",
                success=True,
                metadata={"attempt_count": 1},
            )

    monkeypatch.setattr("hmars.api.routes.health.LLMClientFactory.create_from_runtime", lambda runtime: FakeClient())
    response = TestClient(create_app()).get("/api/v1/llm/smoke-test")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["active_client_type"] == "FakeClient"
    assert body["content_preview"] == "ok"
    assert body["real_llm_success"] is True
    assert "duration_ms" in body
    assert "final_result_source" in body
