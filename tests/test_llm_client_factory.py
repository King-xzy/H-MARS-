"""Tests for LLMClientFactory."""

from hmars.llm.client_factory import LLMClientConfig, LLMClientFactory
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.openai_compatible_client import OpenAICompatibleLLMClient


def test_llm_client_factory_providers() -> None:
    """Factory should create mock only when LLM is disabled or fallback is allowed."""

    assert isinstance(LLMClientFactory.create(), MockLLMClient)
    assert isinstance(LLMClientFactory.create(LLMClientConfig(provider="mock")), MockLLMClient)
    assert isinstance(LLMClientFactory.create(LLMClientConfig(provider="openai_compatible", use_llm=False)), MockLLMClient)
    assert isinstance(LLMClientFactory.create(LLMClientConfig(provider="unknown")), MockLLMClient)


def test_llm_client_factory_real_api_env(monkeypatch) -> None:
    """Factory should create OpenAI-compatible client when real env is complete."""

    monkeypatch.setenv("HMARS_LLM_API_KEY", "key")
    monkeypatch.setenv("HMARS_LLM_BASE_URL", "https://example.com")
    monkeypatch.setenv("HMARS_LLM_MODEL", "model")
    client = LLMClientFactory.create(LLMClientConfig(provider="openai_compatible", use_llm=True))
    assert isinstance(client, OpenAICompatibleLLMClient)


def test_llm_client_factory_strips_env_whitespace(monkeypatch) -> None:
    """Env values copied with trailing spaces should be normalized."""

    monkeypatch.setenv("HMARS_LLM_API_KEY", " key ")
    monkeypatch.setenv("HMARS_LLM_BASE_URL", "https://example.com ")
    monkeypatch.setenv("HMARS_LLM_MODEL", " model-a ")
    client = LLMClientFactory.create(LLMClientConfig(provider="openai_compatible", use_llm=True))

    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.api_key == "key"
    assert client.base_url == "https://example.com"
    assert client.model == "model-a"


def test_llm_client_factory_missing_required_env(monkeypatch) -> None:
    """Factory should not silently fallback when real API is required."""

    monkeypatch.delenv("HMARS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("HMARS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("HMARS_LLM_MODEL", raising=False)
    try:
        LLMClientFactory.create(
            LLMClientConfig(provider="openai_compatible", use_llm=True, fallback_to_mock=False, require_real_api=True)
        )
    except RuntimeError as exc:
        assert "HMARS_LLM_API_KEY" in str(exc)
    else:
        raise AssertionError("missing required real API env should raise")
