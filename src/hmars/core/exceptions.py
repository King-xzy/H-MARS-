"""Custom exceptions for H-MARS infrastructure and data flows."""


class HmarsError(Exception):
    """Base exception for H-MARS errors."""


class ConfigLoadError(HmarsError):
    """Raised when YAML configuration cannot be loaded or parsed."""


class DataLoadError(HmarsError):
    """Raised when sample or production warehouse data cannot be loaded."""


class ValidationError(HmarsError):
    """Raised when repository-level validation blocks execution."""


class PathPlanningError(HmarsError):
    """Raised when path planning infrastructure fails."""


class PathNotFoundError(PathPlanningError):
    """Raised when a planner cannot find a feasible path."""
