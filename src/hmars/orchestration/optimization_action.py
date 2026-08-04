"""Deterministic, validated structural actions proposed by H-MARS agents.

LLMs may propose this schema, but only :class:`OptimizationActionExecutor`
is allowed to mutate a copied schedule.  The raw LLM payload is never applied
directly to a plan.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from pydantic import Field

from hmars.algorithms.allocation_scoring import score_robot_task_assignment
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.task_allocator import build_assignment_fingerprint
from hmars.core.enums import RobotStatus
from hmars.core.models import (
    BatteryPoint,
    ChargingAction,
    GlobalSchedulePlan,
    HmarsBaseModel,
    Position,
    Robot,
    SchedulePlan,
    Task,
    WarehouseMap,
)


class OptimizationActionType(str, Enum):
    """Whitelisted structural schedule transformations."""

    REASSIGN_TASK = "REASSIGN_TASK"
    SWAP_TASK_ORDER = "SWAP_TASK_ORDER"
    INSERT_CHARGE = "INSERT_CHARGE"
    SET_MAPF_PRIORITY = "SET_MAPF_PRIORITY"


class OptimizationAction(HmarsBaseModel):
    """One agent-proposed action with explicit references and evidence."""

    agent: str
    action_type: OptimizationActionType
    target_plan_id: str | None = None
    task_id: str | None = None
    other_task_id: str | None = None
    robot_id: str | None = None
    from_robot_id: str | None = None
    to_robot_id: str | None = None
    charging_position: Position | None = None
    target_battery: float | None = Field(default=None, ge=0.0, le=100.0)
    priority: int | None = Field(default=None, ge=-100, le=100)
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    expected_effect: str = ""


@dataclass(frozen=True)
class ActionValidation:
    """Validation decision for one structural action."""

    accepted: bool
    reason: str


@dataclass(frozen=True)
class ActionExecutionResult:
    """Transaction result, including rollback and structural fingerprints."""

    plan: SchedulePlan
    accepted: tuple[dict[str, Any], ...]
    rejected: tuple[dict[str, Any], ...]
    changed: bool
    rolled_back: bool
    before_fingerprint: str
    after_fingerprint: str
    hard_validation_deferred: bool

    def as_dict(self) -> dict[str, Any]:
        """Return an artifact-safe representation."""

        return {
            "plan": self.plan.model_dump(mode="json"),
            "accepted": list(self.accepted),
            "rejected": list(self.rejected),
            "changed": self.changed,
            "rolled_back": self.rolled_back,
            "before_fingerprint": self.before_fingerprint,
            "after_fingerprint": self.after_fingerprint,
            "hard_validation_deferred": self.hard_validation_deferred,
        }


class OptimizationActionValidator:
    """Validate references, feasibility preconditions, and bounded values."""

    def validate(
        self,
        action: OptimizationAction,
        plan: SchedulePlan,
        context: dict[str, Any] | None = None,
    ) -> ActionValidation:
        """Return a deterministic decision without changing the plan."""

        context = context or {}
        if action.target_plan_id and not _matches_target_plan(action.target_plan_id, plan):
            return ActionValidation(False, "target_plan_mismatch")
        tasks = _tasks_by_id(context)
        robots = _robots_by_id(context)
        assignments = {item.task_id: item for item in plan.assignments}

        if action.action_type == OptimizationActionType.REASSIGN_TASK:
            assignment = assignments.get(str(action.task_id or ""))
            if assignment is None:
                return ActionValidation(False, "task_not_assigned")
            if action.from_robot_id and assignment.robot_id != action.from_robot_id:
                return ActionValidation(False, "from_robot_mismatch")
            target_robot = robots.get(str(action.to_robot_id or ""))
            task = tasks.get(str(action.task_id or ""))
            if target_robot is None:
                return ActionValidation(False, "target_robot_not_found")
            if task is None:
                return ActionValidation(False, "task_not_found")
            if target_robot.robot_id == assignment.robot_id:
                return ActionValidation(False, "assignment_unchanged")
            feasibility = score_robot_task_assignment(
                target_robot,
                task,
                context.get("current_time", 0),
                {"low_battery_threshold": context.get("low_battery_threshold", 30.0)},
            )
            if not feasibility.feasible:
                return ActionValidation(False, f"target_assignment_infeasible:{feasibility.reason}")
            return ActionValidation(True, "validated")

        if action.action_type == OptimizationActionType.SWAP_TASK_ORDER:
            first = assignments.get(str(action.task_id or ""))
            second = assignments.get(str(action.other_task_id or ""))
            if first is None or second is None:
                return ActionValidation(False, "swap_task_not_assigned")
            if first.task_id == second.task_id:
                return ActionValidation(False, "swap_requires_distinct_tasks")
            if first.robot_id != second.robot_id:
                return ActionValidation(False, "swap_tasks_must_share_robot")
            if action.robot_id and first.robot_id != action.robot_id:
                return ActionValidation(False, "swap_robot_mismatch")
            return ActionValidation(True, "validated")

        if action.action_type == OptimizationActionType.INSERT_CHARGE:
            robot_id = str(action.robot_id or "")
            if robot_id not in robots:
                return ActionValidation(False, "charging_robot_not_found")
            robot = robots[robot_id]
            if RobotStatus(robot.status) in {RobotStatus.FAULT, RobotStatus.OFFLINE}:
                return ActionValidation(False, "charging_robot_unavailable")
            if action.task_id and action.task_id not in assignments:
                return ActionValidation(False, "charge_anchor_task_not_assigned")
            if action.task_id and assignments[action.task_id].robot_id != robot_id:
                return ActionValidation(False, "charge_anchor_robot_mismatch")
            if action.target_battery is None:
                return ActionValidation(False, "target_battery_required")
            warehouse_map = _warehouse_map(context)
            if warehouse_map is not None and warehouse_map.charging_zones:
                if action.charging_position is None:
                    return ActionValidation(False, "charging_position_required")
                if action.charging_position not in warehouse_map.charging_zones:
                    return ActionValidation(False, "charging_position_not_registered")
            return ActionValidation(True, "validated")

        if action.action_type == OptimizationActionType.SET_MAPF_PRIORITY:
            if str(action.robot_id or "") not in robots:
                return ActionValidation(False, "mapf_robot_not_found")
            if action.priority is None:
                return ActionValidation(False, "mapf_priority_required")
            return ActionValidation(True, "validated")

        return ActionValidation(False, "unsupported_action_type")


class OptimizationActionExecutor:
    """Apply validated actions to a copy and optionally hard-validate atomically."""

    def __init__(
        self,
        validator: OptimizationActionValidator | None = None,
        hard_validator: HardConstraintValidator | None = None,
    ):
        self.validator = validator or OptimizationActionValidator()
        self.hard_validator = hard_validator or HardConstraintValidator()

    def apply(
        self,
        plan: SchedulePlan | dict[str, Any],
        actions: list[OptimizationAction | dict[str, Any]],
        context: dict[str, Any] | None = None,
        *,
        validate_hard_constraints: bool = True,
    ) -> ActionExecutionResult:
        """Execute a structural transaction; rollback if final hard checks fail."""

        context = context or {}
        original = _coerce_plan(plan)
        working = deepcopy(original)
        before = build_assignment_fingerprint(working.assignments)
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        for raw_action in actions:
            try:
                action = (
                    raw_action
                    if isinstance(raw_action, OptimizationAction)
                    else OptimizationAction(**raw_action)
                )
            except (TypeError, ValueError) as exc:
                rejected.append(
                    {
                        "action": raw_action if isinstance(raw_action, dict) else str(raw_action),
                        "rejected_reason": f"schema_invalid:{exc}",
                    }
                )
                continue
            decision = self.validator.validate(action, working, context)
            if not decision.accepted:
                rejected.append(
                    {
                        **action.model_dump(mode="json"),
                        "rejected_reason": decision.reason,
                    }
                )
                continue
            self._apply_one(working, action, context)
            accepted.append(
                {
                    **action.model_dump(mode="json"),
                    "validation_reason": decision.reason,
                }
            )

        _synchronize_plan_views(working)
        after = build_assignment_fingerprint(working.assignments)
        changed = bool(accepted) and (
            before != after or _non_assignment_action_changed(accepted)
        )
        working.metrics["structural_action_count"] = len(accepted)
        working.metrics["structural_action_rejected_count"] = len(rejected)
        working.metrics["assignment_fingerprint_before_actions"] = before
        working.metrics["assignment_fingerprint"] = after
        working.metrics["structurally_changed_by_agent"] = changed

        if validate_hard_constraints and accepted:
            hard_result = self.hard_validator.validate(
                working,
                {
                    "tasks": list(_tasks_by_id(context).values()),
                },
            )
            if not hard_result.feasible:
                hard_reasons = [asdict(item) for item in hard_result.hard_violations]
                rejected.extend(
                    {
                        **item,
                        "rejected_reason": "hard_constraint_failed",
                        "hard_violations": hard_reasons,
                    }
                    for item in accepted
                )
                return ActionExecutionResult(
                    plan=original,
                    accepted=(),
                    rejected=tuple(rejected),
                    changed=False,
                    rolled_back=True,
                    before_fingerprint=before,
                    after_fingerprint=before,
                    hard_validation_deferred=False,
                )
            working = self.hard_validator.apply_result(working, hard_result)

        return ActionExecutionResult(
            plan=working,
            accepted=tuple(accepted),
            rejected=tuple(rejected),
            changed=changed,
            rolled_back=False,
            before_fingerprint=before,
            after_fingerprint=after,
            hard_validation_deferred=not validate_hard_constraints,
        )

    def _apply_one(
        self,
        plan: SchedulePlan,
        action: OptimizationAction,
        context: dict[str, Any],
    ) -> None:
        assignments = {item.task_id: item for item in plan.assignments}
        if action.action_type == OptimizationActionType.REASSIGN_TASK:
            assignment = assignments[str(action.task_id)]
            assignment.robot_id = str(action.to_robot_id)
            assignment.path = None
            assignment.reason = (
                f"Validated structural reassignment by {action.agent}: {action.reason}"
            )
            return

        if action.action_type == OptimizationActionType.SWAP_TASK_ORDER:
            first = assignments[str(action.task_id)]
            second = assignments[str(action.other_task_id)]
            first.planned_start_time, second.planned_start_time = (
                second.planned_start_time,
                first.planned_start_time,
            )
            first.planned_end_time, second.planned_end_time = (
                second.planned_end_time,
                first.planned_end_time,
            )
            first.path = None
            second.path = None
            return

        if action.action_type == OptimizationActionType.INSERT_CHARGE:
            robot_id = str(action.robot_id)
            schedule = next(
                item for item in plan.robot_schedules if item.robot_id == robot_id
            )
            anchor = assignments.get(str(action.task_id or ""))
            start = max(
                0,
                int(
                    (anchor.planned_start_time - 1)
                    if anchor is not None and anchor.planned_start_time is not None
                    else (schedule.planned_start_time or 0)
                ),
            )
            robot = _robots_by_id(context)[robot_id]
            eligible_points = [
                point
                for point in schedule.battery_curve
                if int(point.time_step) <= start
            ]
            before = (
                max(eligible_points, key=lambda point: point.time_step).battery
                if eligible_points
                else float(robot.battery)
            )
            target = max(before, float(action.target_battery))
            end = start + max(1, int(math.ceil(target - before)))
            schedule.charging_actions.append(
                ChargingAction(
                    planned_start_time=start,
                    planned_end_time=end,
                    battery_before=round(before, 4),
                    battery_after=round(target, 4),
                    charging_position=action.charging_position,
                    reason=f"Validated charge insertion by {action.agent}: {action.reason}",
                )
            )
            schedule.charging_actions.sort(
                key=lambda item: (item.planned_start_time, item.planned_end_time)
            )
            schedule.battery_curve.append(
                BatteryPoint(
                    time_step=end,
                    battery=round(target, 4),
                    source="agent_validated_charge",
                )
            )
            schedule.battery_curve.sort(key=lambda item: item.time_step)
            return

        if action.action_type == OptimizationActionType.SET_MAPF_PRIORITY:
            priorities = plan.metrics.setdefault("mapf_priority_overrides", {})
            priorities[str(action.robot_id)] = int(action.priority)


def parse_optimization_actions(
    values: list[dict[str, Any]] | None,
) -> tuple[list[OptimizationAction], list[dict[str, Any]]]:
    """Parse LLM/advisor output into a strict schema before execution."""

    accepted: list[OptimizationAction] = []
    rejected: list[dict[str, Any]] = []
    for value in values or []:
        try:
            accepted.append(OptimizationAction(**value))
        except (TypeError, ValueError) as exc:
            rejected.append({**value, "rejected_reason": f"schema_invalid:{exc}"})
    return accepted, rejected


def _coerce_plan(plan: SchedulePlan | dict[str, Any]) -> SchedulePlan:
    if isinstance(plan, SchedulePlan):
        return deepcopy(plan)
    if plan.get("plan_scope") == "global":
        return GlobalSchedulePlan(**plan)
    return SchedulePlan(**plan)


def _matches_target_plan(target_plan_id: str, plan: SchedulePlan) -> bool:
    if target_plan_id == plan.plan_id:
        return True
    base = str(plan.metrics.get("base_plan_id") or "")
    if target_plan_id == base:
        return True
    return plan.plan_id.startswith(f"{target_plan_id}__opt_")


def _tasks_by_id(context: dict[str, Any]) -> dict[str, Task]:
    tasks: dict[str, Task] = {}
    for item in context.get("tasks", []):
        task = item if isinstance(item, Task) else Task(**item)
        tasks[task.task_id] = task
    return tasks


def _robots_by_id(context: dict[str, Any]) -> dict[str, Robot]:
    robots: dict[str, Robot] = {}
    for item in context.get("robots", []):
        robot = item if isinstance(item, Robot) else Robot(**item)
        robots[robot.robot_id] = robot
    return robots


def _warehouse_map(context: dict[str, Any]) -> WarehouseMap | None:
    value = context.get("warehouse_map")
    if value is None:
        return None
    return value if isinstance(value, WarehouseMap) else WarehouseMap(**value)


def _synchronize_plan_views(plan: SchedulePlan) -> None:
    assignments_by_robot: dict[str, list[Any]] = {}
    for assignment in plan.assignments:
        assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
    assignments_by_task = {item.task_id: item for item in plan.assignments}
    for record in plan.task_records:
        assignment = assignments_by_task.get(record.task_id)
        if assignment is not None:
            record.assigned_robot = assignment.robot_id
            record.planned_start_time = assignment.planned_start_time
            record.planned_end_time = assignment.planned_end_time
    schedules_by_id = {item.robot_id: item for item in plan.robot_schedules}
    for robot_id, schedule in schedules_by_id.items():
        ordered = sorted(
            assignments_by_robot.get(robot_id, []),
            key=lambda item: (
                item.planned_start_time if item.planned_start_time is not None else 10**9,
                item.task_id,
            ),
        )
        schedule.task_sequence = [item.task_id for item in ordered]
        schedule.route = []


def _non_assignment_action_changed(accepted: list[dict[str, Any]]) -> bool:
    return any(
        item.get("action_type")
        in {
            OptimizationActionType.SWAP_TASK_ORDER.value,
            OptimizationActionType.INSERT_CHARGE.value,
            OptimizationActionType.SET_MAPF_PRIORITY.value,
        }
        for item in accepted
    )
