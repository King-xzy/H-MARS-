"""Tests for run_id binding in saved collaboration artifacts."""

import json

from hmars.a2a.serialization import save_a2a_opinions
from hmars.llm.schemas import LLMMessage, LLMRequest, LLMResponse
from hmars.llm.trace_logger import LLMTraceLogger


def test_a2a_opinions_save_run_id(tmp_path):
    path = save_a2a_opinions([{"agent_name": "JudgeAgent", "metadata": {}}], str(tmp_path), run_id="run-1")
    data = json.loads(open(path, encoding="utf-8").read())
    assert data["run_id"] == "run-1"
    assert data["opinion_count"] == 1
    assert data["opinions"][0]["run_id"] == "run-1"
    assert data["opinions"][0]["metadata"]["run_id"] == "run-1"


def test_llm_trace_save_run_id(tmp_path):
    logger = LLMTraceLogger()
    request = LLMRequest(request_id="r1", model="m", messages=[LLMMessage(role="user", content="hi")], metadata={"agent_name": "JudgeAgent"})
    response = LLMResponse(request_id="r1", provider="openai_compatible", model="m", content="", success=False, error="failed")
    logger.add_record(request, response)
    path = logger.save(str(tmp_path), run_id="run-2")
    data = json.loads(open(path, encoding="utf-8").read())
    assert data[0]["run_id"] == "run-2"
    assert data[0]["metadata"]["run_id"] == "run-2"
