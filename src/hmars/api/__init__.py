"""FastAPI service package reserved for later modules."""
"""FastAPI backend package for H-MARS."""

from hmars.api.app import app, create_app

__all__ = ["app", "create_app"]
