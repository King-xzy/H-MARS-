"""Tests for MCP tools API routes."""

from fastapi.testclient import TestClient

from hmars.api.app import create_app


def test_tools_list_contains_expected_tools():
    response = TestClient(create_app()).get("/api/v1/tools")
    assert response.status_code == 200
    body = response.json()
    names = {tool["name"] for tool in body["tools"]}
    assert body["tool_count"] >= 8
    assert "rule_rag_tool" in names
    assert "game_scoring_tool" in names


def test_get_tool_schema_and_unknown_tool():
    client = TestClient(create_app())
    response = client.get("/api/v1/tools/rule_rag_tool")
    assert response.status_code == 200
    assert response.json()["name"] == "rule_rag_tool"
    missing = client.get("/api/v1/tools/no_such_tool")
    assert missing.status_code == 404
