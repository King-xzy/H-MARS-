"""Pydantic domain models for H-MARS data, scheduling, agents, and reports."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hmars.core.enums import (
    AgentRole,
    ChargerStatus,
    EventType,
    OrderStatus,
    OrderType,
    RobotStatus,
    TaskStatus,
)


class HmarsBaseModel(BaseModel):
    """Base model enabling enum serialization and future schema generation."""

    model_config = ConfigDict(use_enum_values=True, validate_assignment=True)


class Position(HmarsBaseModel):
    """Grid position in the warehouse map."""

    x: int
    y: int


class Item(HmarsBaseModel):
    """Inventory item stored on one or more warehouse shelves."""

    item_id: str
    name: str
    category: str
    weight: float
    fragile: bool = False


class WarehouseMap(HmarsBaseModel):
    """Static warehouse topology for planning, safety checks, and simulation."""

    width: int
    height: int
    obstacles: list[Position]
    narrow_aisles: list[list[Position]]
    workstations: list[Position]
    delivery_points: list[Position]
    charging_zones: list[Position]
    congestion_zones: list[Position]
    metadata: dict[str, Any] = Field(default_factory=dict)


class Order(HmarsBaseModel):
    """Business order that will later be transformed into executable tasks."""

    order_id: str
    item_id: str
    shelf_id: str
    pickup_location: Position
    delivery_location: Position
    priority: int
    deadline: int
    weight: float
    order_type: OrderType
    status: OrderStatus = OrderStatus.PENDING
    created_time: int = 0


class Robot(HmarsBaseModel):
    """AMR/AGV resource state used for allocation, energy, and simulation."""

    robot_id: str
    position: Position
    battery: float
    max_payload: float
    current_load: float = 0.0
    status: RobotStatus = RobotStatus.IDLE
    assigned_task_id: str | None = None
    speed: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Shelf(HmarsBaseModel):
    """Warehouse shelf location and item membership."""

    shelf_id: str
    position: Position
    item_ids: list[str]


class Charger(HmarsBaseModel):
    """Charging pile or charging zone resource."""

    charger_id: str = Field(min_length=1)
    position: Position
    status: ChargerStatus = ChargerStatus.AVAILABLE
    occupied_by: str | None = None
    charging_rate: float = 1.0

    @field_validator("charger_id")
    @classmethod
    def normalize_charger_id(cls, value: str) -> str:
        """Canonicalize the physical identity used by every reservation layer."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("charger_id must contain non-whitespace text")
        return normalized

    @field_validator("charging_rate")
    @classmethod
    def validate_charging_rate(cls, value: float) -> float:
        """Require a finite, strictly positive physical energy rate."""

        normalized = float(value)
        if not math.isfinite(normalized) or normalized <= 0.0:
            raise ValueError("charging_rate must be finite and greater than zero")
        return normalized


class Task(HmarsBaseModel):
    """Executable task generated from an order by the WES layer."""

    task_id: str
    order_id: str
    pickup_location: Position
    delivery_location: Position
    required_payload: float
    priority: int
    deadline: int
    status: TaskStatus = TaskStatus.CREATED
    assigned_robot_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskWave(HmarsBaseModel):
    """Batch of tasks created by the WES task wave generator."""

    wave_id: str
    tasks: list[Task]
    strategy: str
    created_time: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class PathStep(HmarsBaseModel):
    """Single time-expanded location step for a robot path."""

    t: int
    position: Position


class RobotPath(HmarsBaseModel):
    """Planned path and risk metadata for one robot."""

    robot_id: str
    path: list[PathStep]
    distance: float
    estimated_time: int
    congestion_risk: float = 0.0


class BatteryPoint(HmarsBaseModel):
    """Predicted or observed robot battery at one schedule time step."""

    time_step: int
    battery: float
    source: str = "predicted"


class ChargingAction(HmarsBaseModel):
    """Planned charging interval embedded in a global robot schedule."""

    planned_start_time: int
    planned_end_time: int
    battery_before: float
    battery_after: float
    charging_position: Position | None = None
    # A concrete charger identity is optional for legacy artifacts.  New
    # actions can bind execution to one physical charger when multiple
    # resources share a logical charging location.
    charger_id: str | None = Field(default=None, min_length=1)
    # New agent-authored charges bind to one exact task boundary.  ``None``
    # deliberately preserves legacy plans whose binding lived only in plan
    # metrics or was inferred from the declared time interval.
    anchor_task_id: str | None = Field(default=None, min_length=1)
    reason: str = ""

    @field_validator("charger_id", "anchor_task_id")
    @classmethod
    def normalize_optional_identity(cls, value: str | None) -> str | None:
        """Keep explicit identities non-empty while preserving legacy ``None``."""

        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("optional identity must contain non-whitespace text")
        return normalized


class TerminalEgressPlan(HmarsBaseModel):
    """Explicit post-service motion from the final delivery to parking.

    Task completion remains bound to the final assignment's delivery sample.
    This separately typed segment preserves the robot's physical trajectory,
    energy use, and terminal occupancy without extending the task deadline or
    making the robot disappear after a finite dwell timer.
    """

    egress_id: str
    robot_id: str
    after_task_id: str
    planned_start_time: int = Field(ge=0)
    planned_end_time: int = Field(ge=0)
    path: RobotPath
    destination_type: Literal["parking_bay"] = "parking_bay"
    destination_id: str
    destination_position: Position
    hold_until: int | None = Field(default=None, ge=0)
    expected_movement_edges: int = Field(default=0, ge=0)
    expected_energy_consumption: float = Field(default=0.0, ge=0.0)
    selection_source: str = "fixed_home_bay"
    provenance: dict[str, Any] = Field(default_factory=dict)


class GlobalTaskRecord(HmarsBaseModel):
    """Global lifecycle and timing record for a task across all WES waves."""

    task_id: str
    order_id: str
    wave_id: str
    pickup: Position
    delivery: Position
    deadline: int
    release_time: int = 0
    assigned_robot: str | None = None
    status: TaskStatus = TaskStatus.CREATED
    planned_start_time: int | None = None
    planned_end_time: int | None = None


class RobotTaskSequence(HmarsBaseModel):
    """Ordered task, timing, energy, and route view for one robot."""

    robot_id: str
    task_sequence: list[str] = Field(default_factory=list)
    planned_start_time: int | None = None
    planned_end_time: int | None = None
    battery_curve: list[BatteryPoint] = Field(default_factory=list)
    charging_actions: list[ChargingAction] = Field(default_factory=list)
    terminal_egress: TerminalEgressPlan | None = None
    route: list[PathStep] = Field(default_factory=list)
    status: str = "planned"


class Conflict(HmarsBaseModel):
    """Detected path or resource conflict between robots."""

    conflict_id: str
    conflict_type: str
    robot_ids: list[str]
    time_step: int
    position: Position | None = None
    description: str = ""


class AgentOpinion(HmarsBaseModel):
    """Structured opinion emitted by an H-MARS agent for A2A debate."""

    agent_name: str
    role: AgentRole
    plan_id: str | None = None
    position: str
    objective: str
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0


class ToolCallRecord(HmarsBaseModel):
    """Audit record for one MCP-style tool invocation."""

    tool_name: str
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    success: bool
    error_message: str | None = None
    timestamp: str


class ScheduleAssignment(HmarsBaseModel):
    """Assignment of one executable task to one robot and optional path."""

    task_id: str
    order_id: str
    robot_id: str
    path: RobotPath | None = None
    score: float = 0.0
    reason: str = ""
    wave_id: str | None = None
    planned_start_time: int | None = None
    planned_end_time: int | None = None
    status: TaskStatus = TaskStatus.ASSIGNED


class SchedulePlan(HmarsBaseModel):
    """Candidate schedule plan scored by algorithms and judged by agents."""

    plan_id: str
    strategy_name: str
    assignments: list[ScheduleAssignment]
    total_score: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    explanation: str = ""
    plan_scope: Literal["single_wave", "global"] = "single_wave"
    wave_ids: list[str] = Field(default_factory=list)
    task_records: list[GlobalTaskRecord] = Field(default_factory=list)
    robot_schedules: list[RobotTaskSequence] = Field(default_factory=list)


class GlobalSchedulePlan(SchedulePlan):
    """Repository-wide schedule covering every WES wave and task lifecycle."""

    plan_scope: Literal["global"] = "global"


class SimulationEvent(HmarsBaseModel):
    """Event injected into or observed during warehouse simulation."""

    event_id: str
    event_type: EventType
    trigger_time: int
    target_id: str | None = None
    description: str
    payload: dict[str, Any] = Field(default_factory=dict)


class SimulationResult(HmarsBaseModel):
    """Result summary from a warehouse simulation run."""

    simulation_id: str
    selected_plan_id: str
    completed_tasks: list[str]
    failed_tasks: list[str]
    conflicts: list[Conflict]
    events: list[SimulationEvent]
    metrics: dict[str, Any] = Field(default_factory=dict)


class ReplanResult(HmarsBaseModel):
    """Outcome of dynamic replanning after an exception or policy trigger."""

    replan_id: str
    reason: str
    affected_tasks: list[str]
    old_plan_id: str | None
    new_plan_id: str | None
    success: bool
    explanation: str = ""
    skipped: bool = False
    skipped_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    new_plan: SchedulePlan | None = None


class MetricsResult(HmarsBaseModel):
    """Aggregated scheduling and simulation metrics."""

    assigned_task_count: int = 0
    completed_task_count: int = 0
    total_distance: float = 0.0
    average_score: float = 0.0
    conflict_count: int = 0
    rule_violation_count: int = 0
    estimated_completion_time: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class DispatchReport(HmarsBaseModel):
    """Human-readable and machine-readable dispatch decision report."""

    report_id: str
    selected_plan_id: str | None
    summary: str
    key_decisions: list[str]
    risks: list[str]
    metrics: dict[str, Any]
    agent_opinions: list[AgentOpinion] = Field(default_factory=list)


class WarehouseState(HmarsBaseModel):
    """Complete data snapshot consumed by WES, algorithms, agents, and simulation."""

    warehouse_map: WarehouseMap
    orders: list[Order]
    robots: list[Robot]
    shelves: list[Shelf]
    chargers: list[Charger]
    items: list[Item]
    events: list[SimulationEvent] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
