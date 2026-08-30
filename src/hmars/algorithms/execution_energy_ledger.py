"""Authoritative execution-energy projection for hard plan validation.

The planning :class:`~hmars.algorithms.battery_model.BatteryModel` is a
deliberately conservative *soft-risk* estimator.  This module owns the
separate physical ledger used by ``HardConstraintValidator``.  Its arithmetic
matches the deterministic execution engine: observed grid edges consume the
configured movement rate, non-energized ticks consume the configured idle
rate, and charging credit is limited by a registered charger's physical rate.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    charging_step_gain,
)
from hmars.core.enums import ChargerStatus
from hmars.core.models import (
    Charger,
    ChargingAction,
    Position,
    Robot,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
)


EXECUTION_ENERGY_LEDGER_MODEL_ID = (
    "hmars.execution_energy.planned_edge_idle_ledger.v1"
)


@dataclass(frozen=True, slots=True)
class ExecutionEnergyLedgerConfig:
    """Finite physical rates and thresholds used by the hard ledger."""

    movement_energy_rate_per_edge: float = 0.2
    idle_energy_rate_per_step: float = 0.0
    reserve_battery: float = 10.0
    low_battery_threshold: float = 30.0
    safe_battery_threshold: float = 45.0

    def __post_init__(self) -> None:
        for name in (
            "movement_energy_rate_per_edge",
            "idle_energy_rate_per_step",
            "reserve_battery",
            "low_battery_threshold",
            "safe_battery_threshold",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite real number")
        if self.movement_energy_rate_per_edge < 0.0:
            raise ValueError(
                "movement_energy_rate_per_edge must be non-negative"
            )
        if self.idle_energy_rate_per_step < 0.0:
            raise ValueError("idle_energy_rate_per_step must be non-negative")
        for name in (
            "reserve_battery",
            "low_battery_threshold",
            "safe_battery_threshold",
        ):
            if not 0.0 <= float(getattr(self, name)) <= 100.0:
                raise ValueError(f"{name} must be within [0, 100]")
        if self.low_battery_threshold > self.safe_battery_threshold:
            raise ValueError(
                "low_battery_threshold must not exceed safe_battery_threshold"
            )

    def provenance(
        self,
        parameter_sources: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Return explicit model semantics and parameter lineage."""

        return {
            "model_id": EXECUTION_ENERGY_LEDGER_MODEL_ID,
            "scope": "planning_hard_constraint_projection",
            "semantics": "execution_aligned_edge_idle_physical_charging",
            "is_simulation_execution_model": False,
            "matches_simulation_arithmetic": True,
            "components": {
                "movement": (
                    "observed_grid_edges * movement_energy_rate_per_edge"
                ),
                "idle": "non_energized_ticks * idle_energy_rate_per_step",
                "charging": "registered_physical_charger_rate_per_tick",
                "payload": "excluded_from_physical_execution_ledger",
                "turn": "excluded_from_physical_execution_ledger",
                "congestion": "reported_as_soft_risk_not_energy_charged",
            },
            "parameters": {
                "movement_energy_rate_per_edge": float(
                    self.movement_energy_rate_per_edge
                ),
                "idle_energy_rate_per_step": float(
                    self.idle_energy_rate_per_step
                ),
                "reserve_battery": float(self.reserve_battery),
                "low_battery_threshold": float(
                    self.low_battery_threshold
                ),
                "safe_battery_threshold": float(
                    self.safe_battery_threshold
                ),
            },
            "parameter_sources": dict(parameter_sources or {}),
            "units": {
                "battery": "percentage_points",
                "movement": "grid_edges",
                "idle": "execution_time_steps",
            },
        }


class ExecutionEnergyLedger:
    """Project one static plan with execution-aligned physical arithmetic."""

    def __init__(
        self,
        config: ExecutionEnergyLedgerConfig | None = None,
        *,
        parameter_sources: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config or ExecutionEnergyLedgerConfig()
        self.parameter_sources = dict(parameter_sources or {})

    def analyze_plan(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
        chargers: Iterable[Charger],
        warehouse_map: WarehouseMap | None,
    ) -> dict[str, Any]:
        """Return a deterministic, auditable hard-energy ledger.

        The projection intentionally contains no event or replan assumptions;
        it replays only the exact time-position samples and charging intervals
        persisted on ``plan``.  Other hard validators independently reject
        ambiguous paths, invalid charger identities, and resource overloads.
        """

        chargers_tuple = tuple(chargers)
        tasks_by_id = {task.task_id: task for task in tasks}
        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(
                assignment.robot_id,
                [],
            ).append(assignment)
        schedules_by_robot = {
            schedule.robot_id: schedule
            for schedule in plan.robot_schedules
        }
        horizon = _plan_execution_horizon(plan)
        robot_details: list[dict[str, Any]] = []
        task_details: list[dict[str, Any]] = []
        terminal_details: list[dict[str, Any]] = []
        charging_details: list[dict[str, Any]] = []
        approach_failures: list[dict[str, Any]] = []
        warnings: list[str] = []

        for source_robot in robots:
            robot_id = source_robot.robot_id
            assignments = sorted(
                assignments_by_robot.get(robot_id, []),
                key=lambda item: (
                    int(item.planned_start_time or 0),
                    str(item.task_id),
                ),
            )
            schedule = schedules_by_robot.get(robot_id)
            actions = sorted(
                list(schedule.charging_actions) if schedule is not None else [],
                key=lambda item: (
                    int(item.planned_start_time),
                    int(item.planned_end_time),
                    str(item.charger_id or ""),
                ),
            )
            path_samples = _path_samples(plan, robot_id)
            position = source_robot.position
            battery = float(source_robot.battery)
            minimum_battery = battery
            movement_edges = 0
            idle_steps = 0
            movement_energy = 0.0
            idle_energy = 0.0
            charging_energy = 0.0
            battery_history: dict[int, float] = {}
            movement_by_time: dict[int, int] = {}
            idle_by_time: dict[int, int] = {}
            charging_by_time: dict[int, float] = {}
            action_observations: dict[int, dict[str, Any]] = {}
            depleted = battery < 0.0

            for time_step in range(0, horizon + 1):
                active_actions = [
                    (index, action)
                    for index, action in enumerate(actions)
                    if int(action.planned_start_time)
                    <= time_step
                    < int(action.planned_end_time)
                ]
                if len(active_actions) > 1:
                    warnings.append(
                        "execution_energy_charging_time_ambiguous:"
                        f"{robot_id}:{time_step}"
                    )
                charging_executed = False
                if not depleted and len(active_actions) == 1:
                    action_index, action = active_actions[0]
                    observation = action_observations.setdefault(
                        action_index,
                        _charging_observation(
                            robot_id,
                            action_index,
                            action,
                            battery,
                        ),
                    )
                    charger, resolution_error = _resolve_charger(
                        action,
                        chargers_tuple,
                        warehouse_map,
                    )
                    if resolution_error is not None:
                        observation.setdefault("error_code", resolution_error)
                    elif action.charging_position != position:
                        observation.setdefault(
                            "error_code",
                            "charging_position_not_observed",
                        )
                    elif battery < 0.0:
                        observation.setdefault(
                            "error_code",
                            "charging_approach_energy_infeasible",
                        )
                    else:
                        try:
                            received = charging_step_gain(
                                battery,
                                action.battery_after,
                                charger.charging_rate,
                            )
                        except ValueError as exc:
                            observation.setdefault("error_code", str(exc))
                        else:
                            battery = min(100.0, battery + received)
                            charging_energy += received
                            charging_by_time[time_step] = received
                            observation["executed_steps"] += 1
                            observation["received_energy"] = round(
                                float(observation["received_energy"])
                                + received,
                                6,
                            )
                            observation["resolved_charger_id"] = str(
                                charger.charger_id
                            )
                            observation["charging_rate"] = float(
                                charger.charging_rate
                            )
                            charging_executed = True

                moved = False
                if not depleted and not charging_executed:
                    samples = path_samples.get(time_step, [])
                    if len(samples) > 1:
                        warnings.append(
                            "execution_energy_path_time_ambiguous:"
                            f"{robot_id}:{time_step}"
                        )
                    if len(samples) == 1:
                        next_position = samples[0]["position"]
                        edge_count = _manhattan(position, next_position)
                        if edge_count <= 1:
                            position = next_position
                            if edge_count:
                                consumed = (
                                    edge_count
                                    * self.config.movement_energy_rate_per_edge
                                )
                                battery = max(-1.0, battery - consumed)
                                movement_edges += edge_count
                                movement_energy += consumed
                                movement_by_time[time_step] = edge_count
                                moved = True
                        else:
                            warnings.append(
                                "execution_energy_path_discontinuous:"
                                f"{robot_id}:{time_step}:{edge_count}"
                            )

                if not depleted and not charging_executed and not moved:
                    consumed = self.config.idle_energy_rate_per_step
                    battery = max(-1.0, battery - consumed)
                    idle_steps += 1
                    idle_energy += consumed
                    idle_by_time[time_step] = 1

                minimum_battery = min(minimum_battery, battery)
                battery_history[time_step] = round(battery, 6)
                if battery < 0.0:
                    depleted = True

            for action_index, action in enumerate(actions):
                observation = action_observations.setdefault(
                    action_index,
                    _charging_observation(
                        robot_id,
                        action_index,
                        action,
                        battery_history.get(
                            max(0, int(action.planned_start_time) - 1),
                            float(source_robot.battery),
                        ),
                    ),
                )
                observed_after = battery_history.get(
                    max(0, int(action.planned_end_time) - 1),
                    float(source_robot.battery),
                )
                observation.update(
                    observed_battery_after=round(observed_after, 6),
                    credited_target_reached=(
                        observation.get("error_code") is None
                        and observed_after
                        >= float(action.battery_after) - 1e-6
                    ),
                    target_shortfall=round(
                        max(0.0, float(action.battery_after) - observed_after),
                        6,
                    ),
                )
                if observation.get("observed_battery_before", 0.0) < 0.0:
                    evidence = {
                        "robot_id": robot_id,
                        "action_index": action_index,
                        "planned_start_time": int(action.planned_start_time),
                        "planned_end_time": int(action.planned_end_time),
                        "arrival_battery_before": observation[
                            "observed_battery_before"
                        ],
                        "charger_id": action.charger_id,
                        "charging_position": (
                            action.charging_position.model_dump(mode="json")
                            if action.charging_position is not None
                            else None
                        ),
                        "reason": "battery_depleted_before_charger",
                    }
                    approach_failures.append(evidence)
                    warnings.append(
                        "energy_charging_approach_infeasible:"
                        f"{robot_id}:"
                        f"{observation['observed_battery_before']:.4f}"
                    )
                charging_details.append(observation)

            for assignment in assignments:
                detail = _assignment_energy_detail(
                    assignment,
                    tasks_by_id.get(assignment.task_id),
                    source_robot,
                    battery_history,
                    movement_by_time,
                    idle_by_time,
                    charging_by_time,
                    self.config,
                )
                task_details.append(detail)

            if schedule is not None and schedule.terminal_egress is not None:
                terminal_details.append(
                    _terminal_energy_detail(
                        schedule.terminal_egress,
                        source_robot,
                        battery_history,
                        movement_by_time,
                        idle_by_time,
                        self.config,
                    )
                )

            robot_details.append(
                {
                    "robot_id": robot_id,
                    "initial_battery": round(float(source_robot.battery), 6),
                    "final_battery": round(battery, 6),
                    "minimum_battery": round(minimum_battery, 6),
                    "movement_edges": movement_edges,
                    "idle_steps": idle_steps,
                    "movement_energy_consumed": round(movement_energy, 6),
                    "idle_energy_consumed": round(idle_energy, 6),
                    "charging_energy_received": round(charging_energy, 6),
                    "depleted": minimum_battery < 0.0,
                    "reserve_breached": (
                        minimum_battery < self.config.reserve_battery
                    ),
                }
            )

        infeasible_tasks = [
            detail for detail in task_details if detail["feasible"] is not True
        ]
        infeasible_egress = [
            detail
            for detail in terminal_details
            if detail["feasible"] is not True
        ]
        depleted_robots = [
            detail for detail in robot_details if detail["depleted"]
        ]
        return {
            "execution_energy_model": self.config.provenance(
                self.parameter_sources
            ),
            "physical_charging_policy": PHYSICAL_CHARGING_POLICY,
            "projection_horizon": horizon,
            "total_assignment_count": len(task_details),
            "infeasible_assignment_count": len(infeasible_tasks),
            "infeasible_terminal_egress_count": len(infeasible_egress),
            "depleted_robot_count": len(depleted_robots),
            "robot_energy_details": task_details,
            "terminal_egress_energy_details": terminal_details,
            "robot_horizon_energy_details": robot_details,
            "charging_physics_evidence": charging_details,
            "charging_approach_infeasible_actions": approach_failures,
            "warnings": warnings,
        }


def _plan_execution_horizon(plan: SchedulePlan) -> int:
    times = [0]
    for assignment in plan.assignments:
        if assignment.path is not None:
            times.extend(int(step.t) for step in assignment.path.path)
        if assignment.planned_end_time is not None:
            times.append(int(assignment.planned_end_time))
    for schedule in plan.robot_schedules:
        for action in schedule.charging_actions:
            times.append(max(0, int(action.planned_end_time) - 1))
        if schedule.terminal_egress is not None:
            times.append(int(schedule.terminal_egress.planned_end_time))
    return max(times)


def _path_samples(
    plan: SchedulePlan,
    robot_id: str,
) -> dict[int, list[dict[str, Any]]]:
    samples: dict[int, list[dict[str, Any]]] = {}
    for assignment in plan.assignments:
        if assignment.robot_id != robot_id or assignment.path is None:
            continue
        for step in assignment.path.path:
            samples.setdefault(int(step.t), []).append(
                {
                    "segment_type": "task_assignment",
                    "segment_id": assignment.task_id,
                    "position": step.position,
                }
            )
    for schedule in plan.robot_schedules:
        if schedule.robot_id != robot_id or schedule.terminal_egress is None:
            continue
        for step in schedule.terminal_egress.path.path:
            samples.setdefault(int(step.t), []).append(
                {
                    "segment_type": "terminal_egress",
                    "segment_id": schedule.terminal_egress.egress_id,
                    "position": step.position,
                }
            )
    return samples


def _charging_observation(
    robot_id: str,
    action_index: int,
    action: ChargingAction,
    battery_before: float,
) -> dict[str, Any]:
    return {
        "physics_policy": PHYSICAL_CHARGING_POLICY,
        "robot_id": robot_id,
        "action_index": action_index,
        "charger_id": action.charger_id,
        "anchor_task_id": action.anchor_task_id,
        "charging_position": (
            action.charging_position.model_dump(mode="json")
            if action.charging_position is not None
            else None
        ),
        "planned_start_time": int(action.planned_start_time),
        "planned_end_time": int(action.planned_end_time),
        "planned_steps": max(
            0,
            int(action.planned_end_time) - int(action.planned_start_time),
        ),
        "declared_battery_before": float(action.battery_before),
        "declared_battery_after": float(action.battery_after),
        "observed_battery_before": round(float(battery_before), 6),
        "executed_steps": 0,
        "received_energy": 0.0,
    }


def _resolve_charger(
    action: ChargingAction,
    chargers: tuple[Charger, ...],
    warehouse_map: WarehouseMap | None,
) -> tuple[Charger | None, str | None]:
    if action.charging_position is None:
        return None, "charging_position_missing"
    if action.charger_id is not None:
        matches = [
            item
            for item in chargers
            if str(item.charger_id) == str(action.charger_id)
        ]
        if not matches:
            return None, "charging_resource_id_missing"
        if len(matches) > 1:
            return None, "charging_resource_duplicate_id"
    else:
        matches = [
            item for item in chargers if item.position == action.charging_position
        ]
        if not matches:
            return None, "charging_resource_missing"
        if len(matches) > 1:
            return None, "charging_resource_identity_ambiguous"
    charger = matches[0]
    if charger.position != action.charging_position:
        return None, "charging_resource_identity_mismatch"
    if (
        warehouse_map is not None
        and charger.position not in warehouse_map.charging_zones
    ):
        return None, "charging_resource_not_registered_on_map"
    if ChargerStatus(charger.status) != ChargerStatus.AVAILABLE:
        return None, "charging_resource_status_unavailable"
    return charger, None


def _assignment_energy_detail(
    assignment: ScheduleAssignment,
    task: Task | None,
    robot: Robot,
    history: Mapping[int, float],
    movement_by_time: Mapping[int, int],
    idle_by_time: Mapping[int, int],
    charging_by_time: Mapping[int, float],
    config: ExecutionEnergyLedgerConfig,
) -> dict[str, Any]:
    start = int(assignment.planned_start_time or 0)
    end = int(assignment.planned_end_time or start)
    values = [
        value for time_step, value in history.items() if start <= time_step <= end
    ]
    remaining = history.get(end, values[-1] if values else float(robot.battery))
    before = history.get(max(0, start - 1), float(robot.battery))
    minimum = min(values, default=before)
    movement_edges = sum(
        count
        for time_step, count in movement_by_time.items()
        if start <= time_step <= end
    )
    idle_steps = sum(
        count
        for time_step, count in idle_by_time.items()
        if start <= time_step <= end
    )
    received = sum(
        value
        for time_step, value in charging_by_time.items()
        if start <= time_step <= end
    )
    feasible = minimum >= config.reserve_battery
    return {
        "robot_id": assignment.robot_id,
        "task_id": assignment.task_id,
        "segment_type": "task_assignment",
        "planned_start_time": start,
        "planned_end_time": end,
        "battery_before": round(before, 6),
        "remaining_battery": round(remaining, 6),
        "minimum_battery": round(minimum, 6),
        "movement_edges": movement_edges,
        "idle_steps": idle_steps,
        "movement_energy_consumed": round(
            movement_edges * config.movement_energy_rate_per_edge,
            6,
        ),
        "idle_energy_consumed": round(
            idle_steps * config.idle_energy_rate_per_step,
            6,
        ),
        "charging_energy_received": round(received, 6),
        "total_consumption": round(
            movement_edges * config.movement_energy_rate_per_edge
            + idle_steps * config.idle_energy_rate_per_step,
            6,
        ),
        "payload": float(task.required_payload) if task is not None else None,
        "payload_energy_charged": False,
        "feasible": feasible,
        "risk_level": _risk_level(minimum, feasible, config),
    }


def _terminal_energy_detail(
    terminal_egress: Any,
    robot: Robot,
    history: Mapping[int, float],
    movement_by_time: Mapping[int, int],
    idle_by_time: Mapping[int, int],
    config: ExecutionEnergyLedgerConfig,
) -> dict[str, Any]:
    start = int(terminal_egress.planned_start_time)
    end = int(terminal_egress.planned_end_time)
    values = [
        value for time_step, value in history.items() if start <= time_step <= end
    ]
    before = history.get(max(0, start - 1), float(robot.battery))
    remaining = history.get(end, values[-1] if values else before)
    minimum = min(values, default=before)
    movement_edges = sum(
        count
        for time_step, count in movement_by_time.items()
        if start <= time_step <= end
    )
    idle_steps = sum(
        count
        for time_step, count in idle_by_time.items()
        if start <= time_step <= end
    )
    feasible = minimum >= config.reserve_battery
    return {
        "robot_id": terminal_egress.robot_id,
        "task_id": terminal_egress.after_task_id,
        "after_task_id": terminal_egress.after_task_id,
        "egress_id": terminal_egress.egress_id,
        "segment_type": "terminal_egress",
        "planned_start_time": start,
        "planned_end_time": end,
        "battery_before": round(before, 6),
        "remaining_battery": round(remaining, 6),
        "minimum_battery": round(minimum, 6),
        "movement_edges": movement_edges,
        "idle_steps": idle_steps,
        "movement_energy_consumed": round(
            movement_edges * config.movement_energy_rate_per_edge,
            6,
        ),
        "idle_energy_consumed": round(
            idle_steps * config.idle_energy_rate_per_step,
            6,
        ),
        "total_consumption": round(
            movement_edges * config.movement_energy_rate_per_edge
            + idle_steps * config.idle_energy_rate_per_step,
            6,
        ),
        "declared_expected_energy_consumption": round(
            float(terminal_egress.expected_energy_consumption),
            6,
        ),
        "feasible": feasible,
        "risk_level": _risk_level(minimum, feasible, config),
    }


def _risk_level(
    battery: float,
    feasible: bool,
    config: ExecutionEnergyLedgerConfig,
) -> str:
    if not feasible:
        return "infeasible"
    if battery < config.low_battery_threshold:
        return "low_battery"
    if battery < config.safe_battery_threshold:
        return "warning"
    return "normal"


def _manhattan(left: Position, right: Position) -> int:
    return abs(int(left.x) - int(right.x)) + abs(int(left.y) - int(right.y))


__all__ = [
    "EXECUTION_ENERGY_LEDGER_MODEL_ID",
    "ExecutionEnergyLedger",
    "ExecutionEnergyLedgerConfig",
]
