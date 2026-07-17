"""LLM client, prompt, mock, and trace infrastructure for H-MARS."""

from hmars.llm.agent_llm_service import AgentLLMService
from hmars.llm.base_client import BaseLLMClient
from hmars.llm.client_factory import LLMClientConfig, LLMClientFactory
from hmars.llm.mock_client import MockLLMClient
from hmars.llm.openai_compatible_client import OpenAICompatibleLLMClient
from hmars.llm.prompt_manager import PromptManager
from hmars.llm.prompt_template import PromptTemplate
from hmars.llm.runtime_config import LLMRuntimeConfig, load_llm_runtime_config
from hmars.llm.schemas import LLMMessage, LLMRequest, LLMResponse, LLMTraceRecord, LLMUsage, StructuredLLMResult
from hmars.llm.structured_output import extract_json_from_text, parse_json_response, safe_get, validate_required_keys
from hmars.llm.trace_logger import LLMTraceLogger

__all__ = [
    "AgentLLMService",
    "BaseLLMClient",
    "LLMClientConfig",
    "LLMClientFactory",
    "LLMMessage",
    "LLMRequest",
    "LLMResponse",
    "LLMTraceLogger",
    "LLMTraceRecord",
    "LLMUsage",
    "LLMRuntimeConfig",
    "MockLLMClient",
    "OpenAICompatibleLLMClient",
    "PromptManager",
    "PromptTemplate",
    "StructuredLLMResult",
    "extract_json_from_text",
    "load_llm_runtime_config",
    "parse_json_response",
    "safe_get",
    "validate_required_keys",
]
