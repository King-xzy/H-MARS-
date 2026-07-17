"""Base LLM client abstraction."""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from hmars.llm.schemas import LLMMessage, LLMRequest, LLMResponse
from hmars.utils.time_utils import utc_now_str


class BaseLLMClient(ABC):
    """Base client that standardizes errors, timing, and convenience calls."""

    provider: str = "base"
    model: str = "base-model"

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response with exception capture and duration metadata."""

        started = time.perf_counter()
        try:
            response = self._generate(request)
            duration_ms = round((time.perf_counter() - started) * 1000, 4)
            response.metadata.setdefault("duration_ms", duration_ms)
            response.timestamp = response.timestamp or utc_now_str()
            return response
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 4)
            return LLMResponse(
                request_id=request.request_id,
                provider=self.provider,
                model=request.model or self.model,
                content="",
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"duration_ms": duration_ms},
                timestamp=utc_now_str(),
            )

    def generate_text(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Convenience text generation."""

        return self.generate(
            LLMRequest(
                request_id=str(uuid.uuid4()),
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format="text",
                metadata=metadata or {},
            )
        )

    def generate_json(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Convenience JSON generation."""

        return self.generate(
            LLMRequest(
                request_id=str(uuid.uuid4()),
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format="json",
                metadata=metadata or {},
            )
        )

    @abstractmethod
    def _generate(self, request: LLMRequest) -> LLMResponse:
        """Provider-specific generation implementation."""
