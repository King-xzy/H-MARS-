"""Simulation execution, event injection, and dynamic replanning for H-MARS."""

from hmars.simulation.event_handlers import EventHandler
from hmars.simulation.event_injector import EventInjector
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.impact_analyzer import ImpactAnalyzer, ReplanImpact
from hmars.simulation.replan_service import ReplanConfig, ReplanService
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer, RuntimeConflictReport
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyResult,
    MergedPlanSafetyValidator,
    RobotCalendarInterval,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.simulation.schemas import (
    EventInjectionResult,
    ReplanTrigger,
    RuntimeRobotState,
    RuntimeTaskState,
    SimulationFrame,
    SimulationRunResult,
)
from hmars.simulation.serialization import save_simulation_report, save_simulation_result
from hmars.simulation.simulation_clock import SimulationClock
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator
from hmars.simulation.simulation_report import SimulationReportBuilder
from hmars.simulation.simulation_service import SimulationConfig, SimulationService, derive_simulation_end_time

__all__ = [
    "EventHandler",
    "EventInjectionResult",
    "EventInjector",
    "ExecutionEngine",
    "ImpactAnalyzer",
    "MergedPlanSafetyResult",
    "MergedPlanSafetyValidator",
    "ReplanConfig",
    "ReplanService",
    "ReplanImpact",
    "ReplanTrigger",
    "RobotCalendarInterval",
    "RuntimeConflictAnalyzer",
    "RuntimeConflictReport",
    "RuntimeRobotState",
    "RuntimeReservationContext",
    "RuntimeStateBuilder",
    "RuntimeStateStore",
    "RuntimeTaskState",
    "SimulationClock",
    "SimulationConfig",
    "SimulationFrame",
    "SimulationMetricsCalculator",
    "SimulationReportBuilder",
    "SimulationRunResult",
    "SimulationService",
    "derive_simulation_end_time",
    "save_simulation_report",
    "save_simulation_result",
]
