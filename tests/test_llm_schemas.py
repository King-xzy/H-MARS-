"""Tests for LLM schemas."""

import json

from hmars.llm.schemas import LLMMessage, LLMRequest, LLMResponse, StructuredLLMResult


def test_llm_schemas_are_instantiable_and_jsonable() -> None:
    """LLM schemas should serialize with Pydantic JSON mode."""

    message = LLMMessage(role="user", content="hello")
    request = LLMRequest(request_id="req-1", model="mock-llm", messages=[message])
    response = LLMResponse(request_id="req-1", provider="mock", model="mock-llm", content="ok", success=True)
    structured = StructuredLLMResult(success=True, data={"ok": True}, raw_text='{"ok": true}')

    assert request.messages[0].content == "hello"
    assert structured.data["ok"] is True
    json.dumps(response.model_dump(mode="json"), ensure_ascii=False)
