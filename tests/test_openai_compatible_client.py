"""Tests for OpenAICompatibleLLMClient without real networking."""

import requests

from hmars.llm.openai_compatible_client import OpenAICompatibleLLMClient
from hmars.llm.schemas import LLMMessage, LLMRequest


class FakeResponse:
    """Small fake requests response."""

    def __init__(self, payload, status_code: int = 200, text: str = ""):
        self.payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _request() -> LLMRequest:
    return LLMRequest(request_id="req-openai", model="model-a", messages=[LLMMessage(role="user", content="hi")])


def test_openai_compatible_missing_config_returns_failure() -> None:
    """Missing API settings should not make network requests."""

    client = OpenAICompatibleLLMClient(api_key="", base_url="", model="model-a")
    response = client.generate(_request())

    assert response.success is False
    assert "missing" in response.error


def test_openai_compatible_success_monkeypatch(monkeypatch) -> None:
    """Client should parse compatible success responses."""

    def fake_post(*args, **kwargs):
        return FakeResponse(
            {
                "id": "chatcmpl-test",
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is True
    assert response.content == "hello"
    assert response.usage.total_tokens == 5


def test_openai_compatible_exception_monkeypatch(monkeypatch) -> None:
    """HTTP exceptions should return structured failure."""

    def fake_post(*args, **kwargs):
        raise requests.Timeout("timeout")

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is False
    assert "Timeout" in response.error


def test_openai_compatible_retries_transient_connection_error(monkeypatch) -> None:
    """Transient disconnects should be retried before returning failure."""

    calls = {"count": 0}

    def fake_post(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise requests.ConnectionError("remote disconnected")
        return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is True
    assert response.content == "ok"
    assert response.metadata["attempt_count"] == 2


def test_openai_compatible_http_error_includes_body(monkeypatch) -> None:
    """Provider HTTP errors should preserve useful response body text."""

    def fake_post(*args, **kwargs):
        return FakeResponse({}, status_code=400, text='{"error":"bad response_format"}')

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is False
    assert "HTTP 400" in response.error
    assert "bad response_format" in response.error


def test_openai_compatible_empty_content_has_error_metadata(monkeypatch) -> None:
    """Empty assistant content should be classified instead of treated as generic failure."""

    def fake_post(*args, **kwargs):
        return FakeResponse(
            {
                "id": "resp-empty",
                "model": "model-a",
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "internal reasoning"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is False
    assert response.metadata["error_type"] == "empty_content"
    assert response.metadata["finish_reason"] == "stop"
    assert response.metadata["response_id"] == "resp-empty"
    assert "reasoning_content_preview" in response.metadata


def test_openai_compatible_delta_content_is_supported(monkeypatch) -> None:
    """Some compatible providers expose content under choices[0].delta.content."""

    def fake_post(*args, **kwargs):
        return FakeResponse({"choices": [{"delta": {"content": "delta-ok"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())

    assert response.success is True
    assert response.content == "delta-ok"


def test_openai_compatible_classifies_authentication_error(monkeypatch) -> None:
    def fake_post(*args, **kwargs):
        return FakeResponse({}, status_code=401, text='{"error":"invalid api key"}')

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="bad", base_url="https://example.test", model="model-a").generate(_request())
    assert response.success is False
    assert response.metadata["error_category"] == "authentication_error"
    assert response.metadata["http_status_code"] == 401


def test_openai_compatible_classifies_context_too_large(monkeypatch) -> None:
    def fake_post(*args, **kwargs):
        return FakeResponse({}, status_code=400, text='maximum context length exceeded')

    monkeypatch.setattr(requests, "post", fake_post)
    response = OpenAICompatibleLLMClient(api_key="key", base_url="https://example.test", model="model-a").generate(_request())
    assert response.metadata["error_category"] == "context_too_large"
