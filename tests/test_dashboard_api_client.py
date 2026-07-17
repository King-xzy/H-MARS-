"""Tests for dashboard API client."""

import requests

from hmars.dashboard.api_client import HmarsApiClient


class FakeResponse:
    """Minimal fake requests response."""

    def __init__(self, payload, ok=True, text=""):
        self._payload = payload
        self.ok = ok
        self.text = text

    def json(self):
        return self._payload


def test_health_uses_get_and_builds_url(monkeypatch):
    seen = {}

    def fake_get(url, params=None, timeout=0):
        seen["url"] = url
        seen["timeout"] = timeout
        return FakeResponse({"status": "ok"})

    monkeypatch.setattr(requests, "get", fake_get)
    result = HmarsApiClient("http://api.local", timeout=5).health()
    assert result["success"] is True
    assert seen["url"] == "http://api.local/health"
    assert seen["timeout"] == 5


def test_run_full_uses_post(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=0):
        seen["url"] = url
        seen["json"] = json
        return FakeResponse({"run_id": "r1"})

    monkeypatch.setattr(requests, "post", fake_post)
    result = HmarsApiClient("http://api.local").run_full({"run_simulation": True})
    assert result["success"] is True
    assert result["data"]["run_id"] == "r1"
    assert seen["url"] == "http://api.local/api/v1/full-run"


def test_backend_exception_returns_failure(monkeypatch):
    def fake_get(url, params=None, timeout=0):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", fake_get)
    result = HmarsApiClient("http://api.local").status()
    assert result["success"] is False
    assert "offline" in result["error"]
