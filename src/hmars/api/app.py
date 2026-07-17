"""FastAPI application factory for H-MARS."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from hmars.api.error_handlers import register_error_handlers
from hmars.api.routes import artifacts, full_run, health, runs, scheduling, simulation, tools, warehouse
from hmars.llm import LLMClientFactory, load_llm_runtime_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Print LLM startup status without exposing secrets."""

    runtime = load_llm_runtime_config()
    active_client = None
    try:
        active_client = LLMClientFactory.create_from_runtime(runtime).__class__.__name__
    except Exception as exc:
        active_client = f"unavailable ({type(exc).__name__}: {exc})"
    print(f"[LLM] use_llm={runtime.use_llm}")
    print(f"[LLM] provider={runtime.provider}")
    print(f"[LLM] api_key_present={runtime.api_key_present}")
    print(f"[LLM] base_url={runtime.base_url}")
    print(f"[LLM] model={runtime.env_model}")
    print(f"[LLM] fallback_to_mock={runtime.fallback_to_mock}")
    print(f"[LLM] require_real_api={runtime.require_real_api}")
    print(f"[LLM] active_client={active_client}")
    yield


def create_app() -> FastAPI:
    """Create and configure the H-MARS API app."""

    app = FastAPI(
        title="H-MARS API",
        version="0.1.0",
        description="Backend API for H-MARS scheduling, simulation, run tracking, and artifact queries.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(warehouse.router)
    app.include_router(tools.router)
    app.include_router(scheduling.router)
    app.include_router(simulation.router)
    app.include_router(full_run.router)
    app.include_router(runs.router)
    app.include_router(artifacts.router)

    return app


app = create_app()
