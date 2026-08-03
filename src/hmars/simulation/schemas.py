"""Schemas for H-MARS simulation and dynamic replanning."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from hmars.core.enums import EventType, RobotStatus, TaskStatus
from hmars.core.models import Conflict, HmarsBaseModel, Position, ReplanResult, SimulationEvent


class RuntimeRobotState(HmarsBaseModel):
    """Runtime robot state during simulation."""

    robot_id: str
    position: Position
    battery: float
    status: RobotStatus
    current_task_id: str | None = None
    current_path_index: int = 0
    # Cumulative executed movement edges across all tasks and replans.
    completed_path_steps: int = 0
    completed_wait_steps: int = 0
    movement_energy_consumed: float = 0.0
    idle_energy_consumed: float = 0.0
    charging_energy_received: float = 0.0
    charging_episode_count: int = 0
    blocked: bool = False
    fault_reason: str | None = None
    task_phase: str = "idle"
    next_target: Position | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeTaskState(HmarsBaseModel):
    """Runtime task state during simulation."""

    task_id: str
    order_id: str | None = None
    assigned_robot_id: str | None = None
    status: TaskStatus
    pickup_done: bool = False
    delivery_done: bool = False
    start_time: int | None = None
    finish_time: int | None = None
    release_time: int = 0
    delay: int = 0
    phase: str = "pending"
    pickup_location: Position | None = None
    delivery_location: Position | None = None
    replanned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimulationFrame(HmarsBaseModel):
    """One timeline frame of simulation state."""

    time_step: int
    plan_id: str | None = None
    robot_states: list[RuntimeRobotState]
    task_states: list[RuntimeTaskState]
    active_events: list[SimulationEvent] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class EventInjectionResult(HmarsBaseModel):
    """Result of applying a simulation event."""

    event_id: str
    event_type: EventType
    trigger_time: int
    applied: bool
    affected_robot_ids: list[str] = Field(default_factory=list)
    affected_task_ids: list[str] = Field(default_factory=list)
    description: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReplanTrigger(HmarsBaseModel):
    """Reason and scope for a replanning request."""

    trigger_id: str
    time_step: int
    event_id: str | None = None
    reason: str
    affected_robot_ids: list[str] = Field(default_factory=list)
    affected_task_ids: list[str] = Field(default_factory=list)
    severity: str = "medium"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimulationRunResult(HmarsBaseModel):
    """Full simulation result."""

    simulation_id: str
    initial_plan_id: str | None
    final_plan_id: str | None
    frames: list[SimulationFrame]
    injected_events: list[EventInjectionResult]
    replan_triggers: list[ReplanTrigger]
    replan_results: list[ReplanResult]
    event_exposures: list[dict[str, Any]] = Field(default_factory=list)
    completed_tasks: list[str]
    failed_tasks: list[str]
    metrics: dict[str, Any]
    task_metrics: dict[str, Any] = Field(default_factory=dict)
    deadline_metrics: dict[str, Any] = Field(default_factory=dict)
    energy_metrics: dict[str, Any] = Field(default_factory=dict)
    runtime_conflict_report: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    plan_version: str | None = None
    report: str = ""
    saved_path: str | None = None
    quality_report: dict[str, Any] = Field(default_factory=dict)
    quality_gate: dict[str, Any] = Field(default_factory=dict)
