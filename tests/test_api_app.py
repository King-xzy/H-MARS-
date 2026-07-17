"""Tests for FastAPI app construction."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hmars.api.app import create_app


def test_create_app_returns_fastapi():
    app = create_app()
    assert isinstance(app, FastAPI)


def test_routes_and_docs_are_registered():
    app = create_app()
    paths = set(app.openapi()["paths"].keys())
    assert "/health" in paths
    assert "/api/v1/scheduling/run" in paths
    assert "/api/v1/full-run" in paths
    response = TestClient(app).get("/docs")
    assert response.status_code == 200
