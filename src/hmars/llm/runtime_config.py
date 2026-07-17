"""Runtime LLM configuration loading and status helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from hmars.core.config import load_yaml_file


@dataclass(frozen=True)
class LLMRuntimeConfig:
    """Effective runtime configuration for LLM clients."""

    use_llm: bool = False
    provider: str = "mock"
    model: str = "mock-llm"
    api_key_env: str = "HMARS_LLM_API_KEY"
    base_url_env: str = "HMARS_LLM_BASE_URL"
    model_env: str = "HMARS_LLM_MODEL"
    fallback_to_mock: bool = True
    require_real_api: bool = False
    timeout: int = 30
    max_retry: int = 2
    agent_token_budgets: dict[str, dict[str, int]] = field(default_factory=dict)
    api_key_present: bool = False
    base_url: str = ""
    last_error: str | None = None

    @property
    def env_model(self) -> str:
        """Return model read from environment or configured model."""

        return _clean_env_value(os.getenv(self.model_env)) or _expand_env(self.model) or _clean_env_value(self.model)

    @property
    def has_complete_real_api_config(self) -> bool:
        """Return whether API key, base URL, and model are all present."""

        return bool(_clean_env_value(os.getenv(self.api_key_env)) and self.base_url and self.env_model)

    def missing_real_api_vars(self) -> list[str]:
        """Return missing real API environment variable names."""

        missing = []
        if not _clean_env_value(os.getenv(self.api_key_env)):
            missing.append(self.api_key_env)
        if not self.base_url:
            missing.append(self.base_url_env)
        if not self.env_model:
            missing.append(self.model_env)
        return missing

    def status(self, active_client_type: str | None = None, last_error: str | None = None) -> dict[str, Any]:
        """Return API-safe status without exposing secrets."""

        return {
            "use_llm": self.use_llm,
            "llm_provider": self.provider,
            "api_key_present": bool(_clean_env_value(os.getenv(self.api_key_env))),
            "base_url": self.base_url,
            "model": self.env_model,
            "fallback_to_mock": self.fallback_to_mock,
            "require_real_api": self.require_real_api,
            "timeout": self.timeout,
            "max_retry": self.max_retry,
            "agent_token_budgets": self.agent_token_budgets,
            "active_client_type": active_client_type,
            "last_error": last_error if last_error is not None else self.last_error,
        }


def load_llm_runtime_config(config_path: str | Path = "configs/agent_config.yaml") -> LLMRuntimeConfig:
    """Load LLM runtime config from .env, agent_config.yaml, and environment."""

    load_dotenv(override=False)
    data = load_yaml_file(config_path) if Path(config_path).exists() else {}
    llm = data.get("llm", {}) if isinstance(data.get("llm"), dict) else {}
    demo = data.get("demo", {}) if isinstance(data.get("demo"), dict) else {}
    use_llm = _as_bool(llm.get("use_llm", llm.get("enabled", data.get("use_llm", False))))
    provider = _clean_env_value(str(llm.get("provider", data.get("llm_provider", "mock")) or "mock")) or "mock"
    api_key_env = _clean_env_value(str(llm.get("api_key_env", "HMARS_LLM_API_KEY"))) or "HMARS_LLM_API_KEY"
    base_url_env = _clean_env_value(str(llm.get("base_url_env", "HMARS_LLM_BASE_URL"))) or "HMARS_LLM_BASE_URL"
    model_env = _clean_env_value(str(llm.get("model_env", "HMARS_LLM_MODEL"))) or "HMARS_LLM_MODEL"
    fallback_to_mock = _as_bool(llm.get("fallback_to_mock", demo.get("use_mock_llm_when_no_api", True)))
    require_real_api = _as_bool(llm.get("require_real_api", demo.get("require_real_llm", False)))
    model = _expand_env(str(llm.get("model", _clean_env_value(os.getenv(model_env)) or "mock-llm")))
    base_url = _clean_env_value(os.getenv(base_url_env)) or _expand_env(str(llm.get("base_url", "")))
    return LLMRuntimeConfig(
        use_llm=use_llm,
        provider=provider,
        model=model or "mock-llm",
        api_key_env=api_key_env,
        base_url_env=base_url_env,
        model_env=model_env,
        fallback_to_mock=fallback_to_mock,
        require_real_api=require_real_api,
        timeout=int(llm.get("timeout", 30) or 30),
        max_retry=max(0, int(llm.get("max_retry", 2) or 0)),
        agent_token_budgets=_token_budgets(llm.get("agent_token_budgets")),
        api_key_present=bool(_clean_env_value(os.getenv(api_key_env))),
        base_url=base_url,
    )


def _expand_env(value: str) -> str:
    """Expand ${ENV_NAME} values without exposing secrets."""

    value = _clean_env_value(value)
    if value.startswith("${") and value.endswith("}"):
        return _clean_env_value(os.getenv(value[2:-1], ""))
    return value


def _clean_env_value(value: str | None) -> str:
    """Normalize env/config string values while preserving internal spaces."""

    return str(value or "").strip().strip('"').strip("'").strip()


def _as_bool(value: Any) -> bool:
    """Parse bool-ish config values."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _token_budgets(value: Any) -> dict[str, dict[str, int]]:
    """Return validated per-prompt generation budgets from YAML."""

    if not isinstance(value, dict):
        return {}
    budgets: dict[str, dict[str, int]] = {}
    for prompt_name, raw in value.items():
        if not isinstance(raw, dict):
            continue
        normalized: dict[str, int] = {}
        for key in ("default", "retry", "maximum"):
            try:
                parsed = int(raw.get(key, 0) or 0)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                normalized[key] = parsed
        if normalized:
            budgets[str(prompt_name)] = normalized
    return budgets
