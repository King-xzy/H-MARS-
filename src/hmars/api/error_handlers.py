"""Structured error handlers for the H-MARS API."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from hmars.api.schemas import APIErrorResponse

LOGGER = logging.getLogger(__name__)


def register_error_handlers(app: FastAPI) -> None:
    """Register API error handlers."""

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=APIErrorResponse(error="http_error", detail=detail).model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(_: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("Unexpected API error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=APIErrorResponse(error="internal_server_error", detail="Unexpected API error").model_dump(mode="json"),
        )
