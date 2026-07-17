"""Factory for H-MARS LLM clients."""

from __future__ import annotations

import os
from dataclasses import dataclass

from hmars.llm.base_client import BaseLLMClient
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.openai_compatible_client import OpenAICompatibleLLMClient
from hmars.llm.runtime_config import LLMRuntimeConfig, load_llm_runtime_config


@dataclass(frozen=True)
class LLMClientConfig:
    """Configuration for LLM client creation."""

    provider: str = "mock"
    model: str = "mock-llm"
    api_key_env: str = "HMARS_LLM_API_KEY"
    base_url_env: str = "HMARS_LLM_BASE_URL"
    model_env: str = "HMARS_LLM_MODEL"
    timeout: int = 30
    max_retry: int = 1
    default_temperature: float = 0.2
    default_max_tokens: int = 1024
    use_llm: bool = False
    fallback_to_mock: bool = True
    require_real_api: bool = False
    api_key: str | None = None
    base_url: str | None = None


class LLMClientFactory:
    """Create LLM clients from configuration."""

    @staticmethod
    def create(config: LLMClientConfig | None = None) -> BaseLLMClient:
        """Create an LLM client from explicit config.

        Mock is used only when LLM is disabled, provider is mock, or fallback is explicitly allowed.
        """

        config = config or LLMClientConfig()
        provider = _clean(config.provider).lower()
        if not config.use_llm or provider == "mock":
            return MockLLMClient(model=_clean(config.model) or "mock-llm")
        if provider == "openai_compatible":
            api_key = _clean(config.api_key if config.api_key is not None else os.getenv(config.api_key_env))
            base_url = _clean(config.base_url if config.base_url is not None else os.getenv(config.base_url_env))
            model = _clean(os.getenv(config.model_env)) or _clean(config.model)
            missing = []
            if not api_key:
                missing.append(config.api_key_env)
            if not base_url:
                missing.append(config.base_url_env)
            if not model:
                missing.append(config.model_env)
            if missing:
                if config.require_real_api or not config.fallback_to_mock:
                    raise RuntimeError(f"Real LLM API configuration is missing: {', '.join(missing)}")
                return MockLLMClient(model="mock-llm")
            return OpenAICompatibleLLMClient(
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=config.timeout,
                max_retries=config.max_retry + 1,
            )
        if config.require_real_api or not config.fallback_to_mock:
            raise RuntimeError(f"Unsupported LLM provider without fallback: {config.provider}")
        return MockLLMClient(model=_clean(config.model) or "mock-llm")

    @staticmethod
    def create_from_runtime(runtime: LLMRuntimeConfig | None = None) -> BaseLLMClient:
        """Create an LLM client from agent_config.yaml and environment variables."""

        runtime = runtime or load_llm_runtime_config()
        return LLMClientFactory.create(
            LLMClientConfig(
                provider=runtime.provider,
                model=runtime.env_model,
                api_key_env=runtime.api_key_env,
                base_url_env=runtime.base_url_env,
                model_env=runtime.model_env,
                timeout=runtime.timeout,
                max_retry=runtime.max_retry,
                use_llm=runtime.use_llm,
                fallback_to_mock=runtime.fallback_to_mock,
                require_real_api=runtime.require_real_api,
                api_key=_clean(os.getenv(runtime.api_key_env)),
                base_url=runtime.base_url,
            )
        )


def _clean(value: str | None) -> str:
    """Strip accidental whitespace/quotes from env-derived config values."""

    return str(value or "").strip().strip('"').strip("'").strip()
