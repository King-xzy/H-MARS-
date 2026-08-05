"""Deterministic, validated structural actions proposed by H-MARS agents.

LLMs may propose this schema, but only :class:`OptimizationActionExecutor`
is allowed to mutate a copied schedule.  The raw LLM payload is never applied
directly to a plan.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from pydantic import Field

from hmars.algorithms.allocation_scoring import score_robot_task_assignment
from hmars.algorithms.charger_selection import rank_reachable_chargers
from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    required_charging_steps,
)
from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.algorithms.task_allocator import build_assignment_fingerprint
from hmars.core.enums import RobotStatus
from hmars.core.plan_fingerprints import build_schedule_fingerprint
from hmars.core.models import (
    BatteryPoint,
    Charger,
    ChargingAction,
    GlobalSchedulePlan,
    HmarsBaseModel,
    Position,
    Robot,
    RobotTaskSequence,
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
    charger_id: str | None = Field(default=None, min_length=1)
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
    before_assignment_fingerprint: str
    after_assignment_fingerprint: str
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
            "before_assignment_fingerprint": self.before_assignment_fingerprint,
            "after_assignment_fingerprint": self.after_assignment_fingerprint,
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
            if _preserved_duration_swap_timing(first, second) is None:
                return ActionValidation(False, "swap_timing_invalid")
            return ActionValidation(True, "validated")

        if action.action_type == OptimizationActionType.INSERT_CHARGE:
            robot_id = str(action.robot_id or "")
            if robot_id not in robots:
                return ActionValidation(False, "charging_robot_not_found")
            robot = robots[robot_id]
            if RobotStatus(robot.status) in {RobotStatus.FAULT, RobotStatus.OFFLINE}:
                return ActionValidation(False, "charging_robot_unavailable")
            if not str(action.task_id or "").strip():
                return ActionValidation(False, "charge_anchor_task_required")
            if action.task_id not in assignments:
                return ActionValidation(False, "charge_anchor_task_not_assigned")
            if assignments[action.task_id].robot_id != robot_id:
                return ActionValidation(False, "charge_anchor_robot_mismatch")
            if action.target_battery is None:
                return ActionValidation(False, "target_battery_required")
            warehouse_map = _warehouse_map(context)
            if "chargers" in context:
                if warehouse_map is None:
                    return ActionValidation(False, "charging_map_required")
                chargers = _chargers(context)
                if not chargers:
                    return ActionValidation(
                        False,
                        "charging_resource_registry_empty",
                    )
                charger_id = str(action.charger_id or "").strip()
                if not charger_id:
                    return ActionValidation(False, "charger_id_required")
                physical = next(
                    (
                        charger
                        for charger in chargers
                        if charger.charger_id == charger_id
                    ),
                    None,
                )
                if physical is None:
                    return ActionValidation(
                        False,
                        "charging_resource_not_registered",
                    )
                if action.charging_position is None:
                    return ActionValidation(False, "charging_position_required")
                if action.charging_position != physical.position:
                    return ActionValidation(
                        False,
                        "charging_position_resource_mismatch",
                    )
                origin = _charge_anchor_origin(plan, action, context)
                if origin is None:
                    return ActionValidation(
                        False,
                        "charging_anchor_origin_unresolved",
                    )
                reachable = rank_reachable_chargers(
                    origin,
                    chargers,
                    warehouse_map,
                )
                if not reachable:
                    return ActionValidation(
                        False,
                        "no_reachable_available_charger",
                    )
                reachable_ids = {
                    item.charger.charger_id for item in reachable
                }
                if charger_id not in reachable_ids:
                    return ActionValidation(
                        False,
                        "charging_resource_unavailable_or_unreachable",
                    )
                if reachable[0].charger.charger_id != charger_id:
                    return ActionValidation(
                        False,
                        "charging_resource_not_nearest_reachable",
                    )
                if not _charge_has_positive_physical_gain(
                    plan,
                    action,
                    context,
                    charging_rate=physical.charging_rate,
                ):
                    return ActionValidation(
                        False,
                        "charging_target_not_above_current_battery",
                    )
                return ActionValidation(
                    True,
                    "validated_registered_reachable_charger",
                )
            if warehouse_map is not None and warehouse_map.charging_zones:
                if action.charging_position is None:
                    return ActionValidation(False, "charging_position_required")
                if action.charging_position not in warehouse_map.charging_zones:
                    return ActionValidation(False, "charging_position_not_registered")
            if not _charge_has_positive_physical_gain(
                plan,
                action,
                context,
                charging_rate=1.0,
            ):
                return ActionValidation(
                    False,
                    "charging_target_not_above_current_battery",
                )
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
        before_assignment = build_assignment_fingerprint(working.assignments)
        before = _action_semantic_fingerprint(working)
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        parsed_actions: list[tuple[int, OptimizationAction]] = []
        for requested_index, raw_action in enumerate(actions):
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
            parsed_actions.append((requested_index, action))

        parsed_actions, overlap_rejections = _reject_overlapping_task_mutations(
            parsed_actions
        )
        rejected.extend(overlap_rejections)
        parsed_actions, resource_rejections = _normalize_resource_actions(
            parsed_actions,
            working,
        )
        rejected.extend(resource_rejections)

        # Task assignment/order mutations must settle before a charge interval
        # is anchored to a task start.  MAPF priority is metadata consumed by a
        # later stage and therefore remains last.  Original order is preserved
        # within each dependency phase.
        action_order = {
            OptimizationActionType.REASSIGN_TASK: 0,
            OptimizationActionType.SWAP_TASK_ORDER: 0,
            OptimizationActionType.INSERT_CHARGE: 1,
            OptimizationActionType.SET_MAPF_PRIORITY: 2,
        }
        parsed_actions.sort(
            key=lambda item: (
                action_order[item[1].action_type],
                *_canonical_action_order_key(item[1], working),
            )
        )

        for execution_index, (requested_index, action) in enumerate(
            parsed_actions
        ):
            decision = self.validator.validate(action, working, context)
            if not decision.accepted:
                rejected.append(
                    {
                        **action.model_dump(mode="json"),
                        "rejected_reason": decision.reason,
                    }
                )
                continue
            before_action = _action_semantic_fingerprint(working)
            charging_evidence = (
                _charging_application_evidence(working, action, context)
                if action.action_type == OptimizationActionType.INSERT_CHARGE
                else {}
            )
            self._apply_one(working, action, context)
            after_action = _action_semantic_fingerprint(working)
            accepted.append(
                {
                    **action.model_dump(mode="json"),
                    "validation_reason": decision.reason,
                    "requested_action_index": requested_index,
                    "execution_action_index": execution_index,
                    "before_action_semantic_fingerprint": before_action,
                    "after_action_semantic_fingerprint": after_action,
                    "individual_plan_change_observed": (
                        before_action != after_action
                    ),
                    **charging_evidence,
                }
            )

        if accepted:
            _synchronize_plan_views(working)
        after_assignment = build_assignment_fingerprint(working.assignments)
        after = _action_semantic_fingerprint(working)
        changed = any(
            item.get("individual_plan_change_observed") is True
            for item in accepted
        )
        working.metrics["structural_action_count"] = len(accepted)
        working.metrics["structural_action_rejected_count"] = len(rejected)
        working.metrics["assignment_fingerprint_before_actions"] = before_assignment
        working.metrics["assignment_fingerprint"] = after_assignment
        working.metrics["schedule_semantic_fingerprint_before_actions"] = before
        working.metrics["schedule_semantic_fingerprint_after_actions"] = after
        working.metrics["structurally_changed_by_agent"] = changed

        if validate_hard_constraints and accepted:
            hard_context = dict(context)
            hard_context["tasks"] = list(_tasks_by_id(context).values())
            hard_result = self.hard_validator.validate(
                working,
                hard_context,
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
                    before_assignment_fingerprint=before_assignment,
                    after_assignment_fingerprint=before_assignment,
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
            before_assignment_fingerprint=before_assignment,
            after_assignment_fingerprint=after_assignment,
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
            timing = _preserved_duration_swap_timing(first, second)
            if timing is None:  # The validator owns this fail-closed branch.
                return
            second.planned_start_time = timing["new_second_start"]
            second.planned_end_time = timing["new_second_end"]
            first.planned_start_time = timing["new_first_start"]
            first.planned_end_time = timing["new_first_end"]
            first.path = None
            second.path = None
            return

        if action.action_type == OptimizationActionType.INSERT_CHARGE:
            robot_id = str(action.robot_id)
            schedule = next(
                item for item in plan.robot_schedules if item.robot_id == robot_id
            )
            start = _charge_planned_start(plan, action, schedule)
            robot = _robots_by_id(context)[robot_id]
            before = _charge_battery_before(schedule, robot, start)
            target = float(action.target_battery)
            rate, rate_source = _resolve_action_charging_rate(action, context)
            duration = required_charging_steps(before, target, rate)
            end = start + duration
            schedule.charging_actions.append(
                ChargingAction(
                    planned_start_time=start,
                    planned_end_time=end,
                    battery_before=round(before, 4),
                    battery_after=round(target, 4),
                    charger_id=action.charger_id,
                    charging_position=action.charging_position,
                    anchor_task_id=str(action.task_id),
                    reason=(
                        f"Validated charge insertion by {action.agent}: "
                        f"{action.reason} [policy={PHYSICAL_CHARGING_POLICY}, "
                        f"rate={rate:g}, source={rate_source}]"
                    ),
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


def _chargers(context: dict[str, Any]) -> list[Charger]:
    chargers: list[Charger] = []
    for item in context.get("chargers", []):
        chargers.append(item if isinstance(item, Charger) else Charger(**item))
    return chargers


def _warehouse_map(context: dict[str, Any]) -> WarehouseMap | None:
    value = context.get("warehouse_map")
    if value is None:
        return None
    return value if isinstance(value, WarehouseMap) else WarehouseMap(**value)


def _charge_planned_start(
    plan: SchedulePlan,
    action: OptimizationAction,
    schedule: RobotTaskSequence,
) -> int:
    assignments = {item.task_id: item for item in plan.assignments}
    anchor = assignments.get(str(action.task_id or ""))
    return max(
        0,
        int(
            (anchor.planned_start_time - 1)
            if anchor is not None and anchor.planned_start_time is not None
            else (schedule.planned_start_time or 0)
        ),
    )


def _charge_battery_before(
    schedule: RobotTaskSequence,
    robot: Robot,
    start: int,
) -> float:
    eligible_points = [
        point
        for point in schedule.battery_curve
        if int(point.time_step) <= start
    ]
    if eligible_points:
        return float(
            max(eligible_points, key=lambda point: point.time_step).battery
        )
    return float(robot.battery)


def _resolve_action_charging_rate(
    action: OptimizationAction,
    context: dict[str, Any],
) -> tuple[float, str]:
    if "chargers" not in context:
        return 1.0, "legacy_implicit_rate"
    charger_id = str(action.charger_id or "").strip()
    physical = next(
        (
            charger
            for charger in _chargers(context)
            if charger.charger_id == charger_id
        ),
        None,
    )
    if physical is None:
        raise ValueError("charging_resource_not_registered")
    return float(physical.charging_rate), "registered_physical_charger"


def _charge_application_inputs(
    plan: SchedulePlan,
    action: OptimizationAction,
    context: dict[str, Any],
    *,
    charging_rate: float | None = None,
) -> tuple[float, float, float, int] | None:
    robot_id = str(action.robot_id or "")
    schedule = next(
        (
            item
            for item in plan.robot_schedules
            if item.robot_id == robot_id
        ),
        None,
    )
    robot = _robots_by_id(context).get(robot_id)
    if schedule is None or robot is None or action.target_battery is None:
        return None
    start = _charge_planned_start(plan, action, schedule)
    before = _charge_battery_before(schedule, robot, start)
    target = float(action.target_battery)
    rate = (
        float(charging_rate)
        if charging_rate is not None
        else _resolve_action_charging_rate(action, context)[0]
    )
    try:
        steps = required_charging_steps(before, target, rate)
    except ValueError:
        return None
    return before, target, rate, steps


def _charge_has_positive_physical_gain(
    plan: SchedulePlan,
    action: OptimizationAction,
    context: dict[str, Any],
    *,
    charging_rate: float,
) -> bool:
    inputs = _charge_application_inputs(
        plan,
        action,
        context,
        charging_rate=charging_rate,
    )
    return inputs is not None and inputs[3] > 0


def _charging_application_evidence(
    plan: SchedulePlan,
    action: OptimizationAction,
    context: dict[str, Any],
) -> dict[str, Any]:
    inputs = _charge_application_inputs(plan, action, context)
    if inputs is None:
        return {}
    before, target, rate, steps = inputs
    rate_source = _resolve_action_charging_rate(action, context)[1]
    return {
        "charging_physics_policy": PHYSICAL_CHARGING_POLICY,
        "charging_rate": rate,
        "charging_rate_source": rate_source,
        "charging_battery_before": round(before, 4),
        "charging_battery_after": round(target, 4),
        "required_charging_steps": steps,
        "charging_duration_stage": "pre_mapf_schedule_estimate",
        "final_duration_authority": (
            "mapf_post_approach_battery_recalculation"
        ),
    }


def _charge_anchor_origin(
    plan: SchedulePlan,
    action: OptimizationAction,
    context: dict[str, Any],
) -> Position | None:
    """Resolve the robot position immediately before the anchored task."""

    task_id = str(action.task_id or "")
    robot_id = str(action.robot_id or "")
    assignment = next(
        (
            item
            for item in plan.assignments
            if item.task_id == task_id and item.robot_id == robot_id
        ),
        None,
    )
    if (
        assignment is not None
        and assignment.path is not None
        and assignment.path.path
    ):
        return deepcopy(assignment.path.path[0].position)

    tasks = _tasks_by_id(context)
    ordered = sorted(
        (item for item in plan.assignments if item.robot_id == robot_id),
        key=lambda item: (
            item.planned_start_time
            if item.planned_start_time is not None
            else 10**12,
            item.task_id,
        ),
    )
    ordered_ids = [item.task_id for item in ordered]
    if task_id in ordered_ids:
        index = ordered_ids.index(task_id)
        if index > 0:
            previous = tasks.get(ordered[index - 1].task_id)
            if previous is not None:
                return deepcopy(previous.delivery_location)

    same_robot = [item for item in ordered if item.task_id != task_id]
    anchor_start = (
        int(assignment.planned_start_time)
        if assignment is not None
        and assignment.planned_start_time is not None
        else None
    )
    previous_assignments = [
        item
        for item in same_robot
        if item.planned_end_time is not None
        and (
            anchor_start is None
            or int(item.planned_end_time) <= anchor_start
        )
    ]
    if previous_assignments:
        previous_task = tasks.get(previous_assignments[-1].task_id)
        if previous_task is not None:
            return deepcopy(previous_task.delivery_location)
    robot = _robots_by_id(context).get(robot_id)
    return deepcopy(robot.position) if robot is not None else None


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


def _preserved_duration_swap_timing(
    first: Any,
    second: Any,
) -> dict[str, int] | None:
    """Swap adjacent order while preserving each task's own duration and gap."""

    values = (
        first.planned_start_time,
        first.planned_end_time,
        second.planned_start_time,
        second.planned_end_time,
    )
    if any(value is None for value in values):
        return None
    first_start, first_end, second_start, second_end = (
        int(value) for value in values
    )
    first_duration = first_end - first_start
    second_duration = second_end - second_start
    gap = second_start - first_end
    if first_duration <= 0 or second_duration <= 0 or gap < 0:
        return None
    new_second_start = first_start
    new_second_end = new_second_start + second_duration
    new_first_start = new_second_end + gap
    return {
        "new_second_start": new_second_start,
        "new_second_end": new_second_end,
        "new_first_start": new_first_start,
        "new_first_end": new_first_start + first_duration,
    }


def _reject_overlapping_task_mutations(
    actions: list[tuple[int, OptimizationAction]],
) -> tuple[list[tuple[int, OptimizationAction]], list[dict[str, Any]]]:
    """Reject every assignment/order action in an overlapping task set.

    Rejecting only the later action would make the transaction depend on input
    order.  The complete conflicting set therefore fails closed before any
    mutation is executed.  Charging actions are intentionally excluded: they
    run after assignment/order mutations and compute their anchor from the
    resulting schedule.
    """

    task_references: dict[str, list[int]] = {}
    references_by_index: dict[int, set[str]] = {}
    for requested_index, action in actions:
        references: set[str] = set()
        if action.action_type == OptimizationActionType.REASSIGN_TASK:
            if action.task_id:
                references.add(str(action.task_id))
        elif action.action_type == OptimizationActionType.SWAP_TASK_ORDER:
            references.update(
                str(task_id)
                for task_id in (action.task_id, action.other_task_id)
                if task_id
            )
        if not references:
            continue
        references_by_index[requested_index] = references
        for task_id in references:
            task_references.setdefault(task_id, []).append(requested_index)

    conflicting_tasks = {
        task_id
        for task_id, requested_indices in task_references.items()
        if len(requested_indices) > 1
    }
    conflicting_indices = {
        requested_index
        for requested_index, references in references_by_index.items()
        if references & conflicting_tasks
    }
    if not conflicting_indices:
        return actions, []

    executable: list[tuple[int, OptimizationAction]] = []
    rejected: list[dict[str, Any]] = []
    for requested_index, action in actions:
        if requested_index not in conflicting_indices:
            executable.append((requested_index, action))
            continue
        action_conflicts = sorted(
            references_by_index.get(requested_index, set()) & conflicting_tasks
        )
        rejected.append(
            {
                **action.model_dump(mode="json"),
                "requested_action_index": requested_index,
                "rejected_reason": "overlapping_task_mutation_conflict",
                "conflicting_task_ids": action_conflicts,
            }
        )
    return executable, rejected


def _normalize_resource_actions(
    actions: list[tuple[int, OptimizationAction]],
    plan: SchedulePlan,
) -> tuple[list[tuple[int, OptimizationAction]], list[dict[str, Any]]]:
    """Fail closed on ambiguous charge/priority groups and deduplicate safely."""

    rejected_indices: set[int] = set()
    duplicate_priority_indices: set[int] = set()

    charge_groups: dict[tuple[str, str], list[int]] = {}
    priority_groups: dict[str, list[tuple[int, OptimizationAction]]] = {}
    for requested_index, action in actions:
        if action.action_type == OptimizationActionType.INSERT_CHARGE:
            robot_id = str(action.robot_id or "")
            anchor_task_id = str(action.task_id or "").strip()
            if robot_id and anchor_task_id:
                charge_groups.setdefault(
                    (robot_id, anchor_task_id),
                    [],
                ).append(requested_index)
        elif action.action_type == OptimizationActionType.SET_MAPF_PRIORITY:
            robot_id = str(action.robot_id or "")
            if robot_id:
                priority_groups.setdefault(robot_id, []).append(
                    (requested_index, action)
                )

    for indices in charge_groups.values():
        if len(indices) > 1:
            rejected_indices.update(indices)

    for grouped in priority_groups.values():
        priorities = {action.priority for _, action in grouped}
        if len(priorities) > 1:
            rejected_indices.update(index for index, _ in grouped)
            continue
        if len(grouped) > 1:
            ordered = sorted(
                grouped,
                key=lambda item: _stable_action_proposal_id(item[1]),
            )
            duplicate_priority_indices.update(
                index for index, _ in ordered[1:]
            )

    executable: list[tuple[int, OptimizationAction]] = []
    rejected: list[dict[str, Any]] = []
    for requested_index, action in actions:
        if requested_index in rejected_indices:
            reason = (
                "conflicting_charge_anchor_actions"
                if action.action_type == OptimizationActionType.INSERT_CHARGE
                else "conflicting_mapf_priority_actions"
            )
            rejected.append(
                {
                    **action.model_dump(mode="json"),
                    "requested_action_index": requested_index,
                    "rejected_reason": reason,
                    "stable_proposal_id": _stable_action_proposal_id(action),
                }
            )
            continue
        if requested_index in duplicate_priority_indices:
            rejected.append(
                {
                    **action.model_dump(mode="json"),
                    "requested_action_index": requested_index,
                    "rejected_reason": "duplicate_mapf_priority_action",
                    "stable_proposal_id": _stable_action_proposal_id(action),
                }
            )
            continue
        executable.append((requested_index, action))
    return executable, rejected


def _canonical_action_order_key(
    action: OptimizationAction,
    plan: SchedulePlan,
) -> tuple[Any, ...]:
    """Return an input-order-independent key within an execution phase."""

    proposal_id = _stable_action_proposal_id(action)
    if action.action_type == OptimizationActionType.INSERT_CHARGE:
        start = _charge_anchor_planned_start(action, plan)
        return (
            str(action.robot_id or ""),
            start if start is not None else 10**12,
            str(action.task_id or ""),
            proposal_id,
        )
    if action.action_type == OptimizationActionType.SET_MAPF_PRIORITY:
        return (
            str(action.robot_id or ""),
            int(action.priority or 0),
            proposal_id,
        )
    return (proposal_id,)


def _charge_anchor_planned_start(
    action: OptimizationAction,
    plan: SchedulePlan,
) -> int | None:
    """Resolve the planned anchor used to order and group charge proposals."""

    if action.task_id:
        assignment = next(
            (
                item
                for item in plan.assignments
                if item.task_id == str(action.task_id)
            ),
            None,
        )
        if assignment is not None and assignment.planned_start_time is not None:
            return int(assignment.planned_start_time)
    schedule = next(
        (
            item
            for item in plan.robot_schedules
            if item.robot_id == str(action.robot_id or "")
        ),
        None,
    )
    if schedule is not None and schedule.planned_start_time is not None:
        return int(schedule.planned_start_time)
    return None


def _stable_action_proposal_id(action: OptimizationAction) -> str:
    """Use the persisted proposal identity, with a semantic fallback."""

    evidence = action.evidence if isinstance(action.evidence, dict) else {}
    proposal_id = str(evidence.get("proposal_id") or "")
    if proposal_id:
        return proposal_id
    payload = {
        "agent": action.agent,
        "action_type": action.action_type,
        "target_plan_id": action.target_plan_id,
        "task_id": action.task_id,
        "other_task_id": action.other_task_id,
        "robot_id": action.robot_id,
        "from_robot_id": action.from_robot_id,
        "to_robot_id": action.to_robot_id,
        "charger_id": action.charger_id,
        "charging_position": (
            action.charging_position.model_dump(mode="json")
            if action.charging_position is not None
            else None
        ),
        "target_battery": action.target_battery,
        "priority": action.priority,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return f"action_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _action_semantic_fingerprint(plan: SchedulePlan) -> str:
    """Hash canonical schedule semantics plus action-consumed MAPF priority."""

    payload = {
        "schedule_fingerprint": build_schedule_fingerprint(plan),
        "mapf_priority_overrides": plan.metrics.get(
            "mapf_priority_overrides", {}
        ),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
