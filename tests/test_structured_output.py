"""Tests for structured output parsing."""

from hmars.llm.structured_output import parse_json_response, safe_get, validate_required_keys


def test_parse_json_response_variants_and_helpers() -> None:
    """Parser should handle plain JSON, markdown blocks, and failures."""

    plain = parse_json_response('{"decision": {"selected_plan_id": "p1"}}')
    block = parse_json_response('```json\n{"ok": true}\n```')
    bad = parse_json_response("not json")

    assert plain.success is True
    assert block.success is True
    assert bad.success is False
    assert safe_get(plain.data, "decision.selected_plan_id") == "p1"
    assert validate_required_keys(plain.data, ["decision.selected_plan_id", "decision.reason"]) == ["decision.reason"]
