"""Dynamic replanning service for simulation events."""

from __future__ import annotations

import uuid
from copy import deepcopy
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import Position, ReplanResult, RobotTaskSequence, SchedulePlan, Task, TaskWave, WarehouseState
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry
from hmars.simulation.impact_analyzer import ImpactAnalyzer
from hmars.simulation.runtime_reservations import (
    MergedPlanSafetyValidator,
    RuntimeReservationContext,
)
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeTaskState


@dataclass(frozen=True)
class ReplanConfig:
    """Safety and scope policy for runtime replanning."""

    policy: Literal["adaptive_safe", "local_safe", "global"] = "adaptive_safe"
    max_scope_expansions: int = 1
    enable_global_fallback: bool = True
    terminal_dwell_steps: int = 2
    reservation_horizon_padding: int = 20
    mapf_max_time: int = 200


class ReplanService:
    """Bounded replanning with retained reservations and fail-closed adoption."""

    def __init__(
        self,
        impact_analyzer: ImpactAnalyzer | None = None,
        deep_evaluation_top_k: int = 2,
        config: ReplanConfig | None = None,
        safety_validator: MergedPlanSafetyValidator | None = None,
    ):
        """Create replanning service."""

        self.impact_analyzer = impact_analyzer or ImpactAnalyzer()
        self.deep_evaluation_top_k = max(1, int(deep_evaluation_top_k))
        self.config = config or ReplanConfig()
        self.safety_validator = safety_validator or MergedPlanSafetyValidator()

    def replan(
        self,
        trigger: ReplanTrigger,
        current_state: WarehouseState,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        remaining_tasks: list[RuntimeTaskState],
    ) -> ReplanResult:
        """Generate, merge, and structurally validate a runtime plan."""

        try:
            impact = self.impact_analyzer.analyze(trigger, current_plan, runtime_store, remaining_tasks)
            remaining = {
                task.task_id: task
                for task in remaining_tasks
                if task.status != TaskStatus.COMPLETED
            }
            initial_task_ids = {task_id for task_id in impact.affected_task_ids if task_id in remaining}
            if not initial_task_ids:
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=[],
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=current_plan.plan_id,
                    success=True,
                    explanation="Impact analysis found no unfinished task requiring a plan change.",
                    metadata={"same_plan_id": True, "local_replan": True, "impact": impact.__dict__},
                )
            faulted = {
                robot.robot_id
                for robot in runtime_store.robots.values()
                if robot.status == RobotStatus.FAULT or robot.blocked
            }
            healthy_robot_ids = {
                robot_id
                for robot_id, robot in runtime_store.robots.items()
                if robot_id not in faulted and robot.status != RobotStatus.FAULT
            }
            initial_robot_ids = set(impact.candidate_robot_ids) & healthy_robot_ids
            scopes = self._build_attempt_scopes(
                initial_task_ids,
                initial_robot_ids,
                current_plan,
                remaining,
                healthy_robot_ids,
            )
            attempt_trace: list[dict[str, object]] = []
            blocked_cells = _blocked_cell_tuples(trigger)
            for attempt_index, (scope_name, task_ids, robot_ids) in enumerate(scopes, start=1):
                attempt = self._attempt_replan(
                    trigger=trigger,
                    current_state=current_state,
                    current_plan=current_plan,
                    runtime_store=runtime_store,
                    remaining=remaining,
                    task_ids=task_ids,
                    robot_ids=robot_ids,
                    blocked_cells=blocked_cells,
                    scope_name=scope_name,
                    attempt_index=attempt_index,
                )
                attempt_trace.append(attempt["trace"])
                if attempt.get("new_plan") is None:
                    continue
                new_plan = attempt["new_plan"]
                local_plan = attempt["local_plan"]
                validation = attempt["validation"]
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=sorted(task_ids),
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=new_plan.plan_id,
                    success=True,
                    explanation=(
                        f"Runtime replanning adopted the {scope_name} scope after retained-suffix "
                        f"time-space and resource validation; excluded faulted robots: {sorted(faulted)}."
                    ),
                    metadata={
                        "same_plan_id": False,
                        "excluded_faulted_robots": sorted(faulted),
                        "runtime_task_count": len(task_ids),
                        "validation_feasible": True,
                        "merged_plan_validation": validation.to_dict(),
                        "local_replan": scope_name in {"local", "expanded_local"},
                        "scope_name": scope_name,
                        "scope_expansion_count": max(0, attempt_index - 1),
                        "global_fallback_used": scope_name == "global_fallback",
                        "global_replan_used": scope_name in {"global", "global_fallback"},
                        "impact": impact.__dict__,
                        "local_plan_id": local_plan.plan_id,
                        "preserved_assignment_count": len(current_plan.assignments)
                        - len([item for item in current_plan.assignments if item.task_id in task_ids]),
                        "reservation_context": attempt["reservation_context"].to_metadata(),
                        "attempt_trace": attempt_trace,
                    },
                    new_plan=new_plan,
                )
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=sorted(initial_task_ids),
                old_plan_id=current_plan.plan_id,
                new_plan_id=None,
                success=False,
                explanation=(
                    "All configured replanning scopes were rejected or failed; "
                    "the active plan was left unchanged (fail-closed)."
                ),
                metadata={
                    "impact": impact.__dict__,
                    "excluded_faulted_robots": sorted(faulted),
                    "validation_feasible": False,
                    "global_fallback_enabled": self.config.enable_global_fallback,
                    "attempt_trace": attempt_trace,
                },
            )
        except Exception as exc:
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=[task.task_id for task in remaining_tasks],
                old_plan_id=current_plan.plan_id,
                new_plan_id=None,
                success=False,
                explanation=f"Replanning failed: {type(exc).__name__}: {exc}",
            )

    def _build_attempt_scopes(
        self,
        initial_task_ids: set[str],
        initial_robot_ids: set[str],
        current_plan: SchedulePlan,
        remaining: dict[str, RuntimeTaskState],
        healthy_robot_ids: set[str],
    ) -> list[tuple[str, set[str], set[str]]]:
        global_scope = (set(remaining), set(healthy_robot_ids))
        if self.config.policy == "global":
            return [("global", *global_scope)] if all(global_scope) else []

        scopes: list[tuple[str, set[str], set[str]]] = [
            ("local", set(initial_task_ids), set(initial_robot_ids))
        ]
        if self.config.policy == "local_safe":
            return [
                (name, task_ids, robot_ids)
                for name, task_ids, robot_ids in scopes
                if task_ids and robot_ids
            ]
        if self.config.max_scope_expansions > 0:
            expanded_robots = set(initial_robot_ids)
            expanded_tasks = set(initial_task_ids)
            for assignment in current_plan.assignments:
                if assignment.task_id not in remaining:
                    continue
                if assignment.robot_id in expanded_robots or assignment.task_id in expanded_tasks:
                    expanded_tasks.add(assignment.task_id)
                    if assignment.robot_id in healthy_robot_ids:
                        expanded_robots.add(assignment.robot_id)
            # A bounded expansion may use all healthy helpers, while retaining
            # unrelated tasks unless their robot calendar is pulled into scope.
            expanded_robots.update(healthy_robot_ids)
            if expanded_tasks != initial_task_ids or expanded_robots != initial_robot_ids:
                scopes.append(("expanded_local", expanded_tasks, expanded_robots))
        if self.config.enable_global_fallback:
            if not scopes or global_scope != (scopes[-1][1], scopes[-1][2]):
                scopes.append(("global_fallback", *global_scope))
        return [
            (name, task_ids, robot_ids)
            for name, task_ids, robot_ids in scopes
            if task_ids and robot_ids
        ]

    def _attempt_replan(
        self,
        *,
        trigger: ReplanTrigger,
        current_state: WarehouseState,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        remaining: dict[str, RuntimeTaskState],
        task_ids: set[str],
        robot_ids: set[str],
        blocked_cells: set[tuple[int, int]],
        scope_name: str,
        attempt_index: int,
    ) -> dict[str, object]:
        trace: dict[str, object] = {
            "attempt": attempt_index,
            "scope": scope_name,
            "task_count": len(task_ids),
            "robot_count": len(robot_ids),
            "task_ids": sorted(task_ids),
            "robot_ids": sorted(robot_ids),
            "accepted": False,
        }
        updated_state = self._runtime_state_for_scope(
            current_state,
            runtime_store,
            robot_ids,
            blocked_cells,
            trigger,
        )
        if not updated_state.robots:
            trace["rejected_reason"] = "no_available_robots"
            return {"trace": trace}
        runtime_tasks = self._reconstruct_runtime_tasks(
            updated_state,
            runtime_store,
            [remaining[task_id] for task_id in sorted(task_ids) if task_id in remaining],
            trigger,
        )
        if len(runtime_tasks) != len(task_ids):
            trace["rejected_reason"] = "runtime_task_reconstruction_incomplete"
            trace["reconstructed_task_count"] = len(runtime_tasks)
            return {"trace": trace}

        context = RuntimeReservationContext.build(
            current_plan,
            runtime_store,
            updated_state.warehouse_map,
            updated_state.chargers,
            affected_task_ids=task_ids,
            current_time=trigger.time_step,
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            horizon_padding=self.config.reservation_horizon_padding,
            minimum_horizon=trigger.time_step + self.config.mapf_max_time,
        )
        self._place_robots_at_calendar_tail(updated_state, context)
        pending_order_ids = {task.order_id for task in runtime_tasks}
        updated_state.orders = [
            order for order in updated_state.orders if order.order_id in pending_order_ids
        ]
        wave = TaskWave(
            wave_id=f"runtime_replan_{trigger.time_step}_{attempt_index}",
            tasks=runtime_tasks,
            strategy=f"runtime_event_replan:{scope_name}",
            created_time=trigger.time_step,
            metadata={
                "trigger_id": trigger.trigger_id,
                "event_id": trigger.event_id,
                "scope": scope_name,
            },
        )
        registry = create_default_registry("data/sample")
        # Runtime proposals are transient.  The general ToolChainRunner always
        # persists its registry log even when individual tools receive
        # save_artifacts=False; suppress that one write here so a locked
        # production outputs directory cannot turn a safe replan into failure.
        registry.save_logs = lambda output_dir="outputs/agent_traces": None  # type: ignore[method-assign]
        result = ToolChainRunner(registry).run_full_scheduling_chain(
            "data/sample",
            deep_evaluation_top_k=self.deep_evaluation_top_k,
            optimization_profile={
                "run_id": f"{trigger.trigger_id}:{attempt_index}",
                "optimization_round": 1,
                "save_artifacts": False,
                "deep_evaluation_top_k": self.deep_evaluation_top_k,
            },
            warehouse_state=updated_state.model_dump(mode="json"),
            task_waves=[wave.model_dump(mode="json")],
        )
        if not result.get("success") or not result.get("best_plan"):
            trace["rejected_reason"] = "tool_chain_failed"
            trace["failed_tool_name"] = result.get("failed_tool_name")
            return {"trace": trace, "reservation_context": context}
        local_plan = SchedulePlan(**result["best_plan"])
        # The general tool chain validates a standalone local plan.  Recompute
        # its paths against the retained global suffix before attempting merge.
        for assignment in local_plan.assignments:
            assignment.path = None
            assignment.planned_start_time = None
            assignment.planned_end_time = None
        local_plan = PrioritizedMAPFPlanner(
            updated_state.warehouse_map,
            max_time=self.config.mapf_max_time,
            allow_wait=True,
            reservation_table=context.reservation_table,
            robot_available_time=context.robot_available_time,
            start_time_floor=trigger.time_step,
        ).plan_for_assignments(local_plan, updated_state.robots, runtime_tasks)
        merged = _merge_local_plan(
            current_plan,
            local_plan,
            task_ids,
            trigger.time_step,
            paths_are_absolute=True,
        )
        merged.metrics["runtime_replan_trigger_id"] = trigger.trigger_id
        merged.metrics["runtime_replan_time"] = trigger.time_step
        merged.metrics["runtime_replan_scope"] = scope_name
        validation = self.safety_validator.validate(
            merged,
            runtime_store,
            updated_state.warehouse_map,
            updated_state.chargers,
            current_time=trigger.time_step,
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
        )
        trace["merged_plan_validation"] = validation.to_dict()
        if not validation.feasible:
            trace["rejected_reason"] = "merged_plan_unsafe"
            return {
                "trace": trace,
                "local_plan": local_plan,
                "reservation_context": context,
                "validation": validation,
            }
        trace["accepted"] = True
        return {
            "trace": trace,
            "local_plan": local_plan,
            "new_plan": merged,
            "reservation_context": context,
            "validation": validation,
        }

    @staticmethod
    def _runtime_state_for_scope(
        current_state: WarehouseState,
        runtime_store: RuntimeStateStore,
        robot_ids: set[str],
        blocked_cells: set[tuple[int, int]],
        trigger: ReplanTrigger,
    ) -> WarehouseState:
        updated_state = deepcopy(current_state)
        available = []
        for robot in updated_state.robots:
            runtime_robot = runtime_store.get_robot(robot.robot_id)
            if (
                runtime_robot is None
                or robot.robot_id not in robot_ids
                or runtime_robot.status == RobotStatus.FAULT
                or runtime_robot.blocked
            ):
                continue
            robot.position = deepcopy(runtime_robot.position)
            robot.battery = runtime_robot.battery
            robot.status = RobotStatus.IDLE
            robot.assigned_task_id = None
            available.append(robot)
        updated_state.robots = available
        existing_obstacles = {(item.x, item.y) for item in updated_state.warehouse_map.obstacles}
        for x, y in sorted(blocked_cells - existing_obstacles):
            updated_state.warehouse_map.obstacles.append(Position(x=x, y=y))
        charger_id = trigger.metadata.get("charger_id")
        for charger in updated_state.chargers:
            if charger.charger_id == charger_id:
                charger.status = ChargerStatus.OCCUPIED
        return updated_state

    @staticmethod
    def _reconstruct_runtime_tasks(
        updated_state: WarehouseState,
        runtime_store: RuntimeStateStore,
        scoped_tasks: list[RuntimeTaskState],
        trigger: ReplanTrigger,
    ) -> list[Task]:
        orders_by_id = {order.order_id: order for order in updated_state.orders}
        runtime_tasks: list[Task] = []
        for runtime_task in scoped_tasks:
            order = orders_by_id.get(str(runtime_task.order_id))
            if order is None or runtime_task.pickup_location is None or runtime_task.delivery_location is None:
                continue
            pickup = runtime_task.pickup_location
            if runtime_task.pickup_done and runtime_task.assigned_robot_id:
                runtime_robot = runtime_store.get_robot(runtime_task.assigned_robot_id)
                if runtime_robot is not None:
                    pickup = runtime_robot.position
            runtime_tasks.append(
                Task(
                    task_id=runtime_task.task_id,
                    order_id=order.order_id,
                    pickup_location=deepcopy(pickup),
                    delivery_location=deepcopy(runtime_task.delivery_location),
                    required_payload=order.weight,
                    priority=order.priority,
                    deadline=max(order.deadline, trigger.time_step + 1),
                    metadata={
                        "order_type": order.order_type,
                        "runtime_replan": True,
                        "pickup_already_completed": runtime_task.pickup_done,
                    },
                )
            )
        return runtime_tasks

    @staticmethod
    def _place_robots_at_calendar_tail(
        updated_state: WarehouseState,
        context: RuntimeReservationContext,
    ) -> None:
        for robot in updated_state.robots:
            intervals = context.robot_calendars.get(robot.robot_id, ())
            if not intervals:
                continue
            tail = max(intervals, key=lambda item: (item.end_time, item.task_id))
            if tail.end_position is not None:
                robot.position = Position(x=tail.end_position[0], y=tail.end_position[1])


def _merge_local_plan(
    current_plan: SchedulePlan,
    local_plan: SchedulePlan,
    affected_task_ids: set[str],
    current_time: int,
    *,
    paths_are_absolute: bool = False,
) -> SchedulePlan:
    """Merge validated local assignments while preserving unaffected global work."""

    merged = deepcopy(current_plan)
    local = deepcopy(local_plan)
    if not paths_are_absolute:
        for assignment in local.assignments:
            if assignment.path is not None:
                for step in assignment.path.path:
                    step.t += current_time
            if assignment.planned_start_time is not None:
                assignment.planned_start_time += current_time
            if assignment.planned_end_time is not None:
                assignment.planned_end_time += current_time
    merged.assignments = [item for item in merged.assignments if item.task_id not in affected_task_ids] + local.assignments
    merged.assignments.sort(key=lambda item: (item.planned_start_time or 0, item.robot_id, item.task_id))
    local_records = {item.task_id: item for item in local.task_records}
    if not paths_are_absolute:
        for record in local_records.values():
            if record.planned_start_time is not None:
                record.planned_start_time += current_time
            if record.planned_end_time is not None:
                record.planned_end_time += current_time
    merged.task_records = [item for item in merged.task_records if item.task_id not in affected_task_ids] + list(local_records.values())
    merged.robot_schedules = _rebuild_robot_schedules(merged)
    merged.plan_id = f"{current_plan.plan_id}_local_replan_t{current_time}_{str(uuid.uuid4())[:8]}"
    merged.metrics = {
        **current_plan.metrics,
        "runtime_local_replan": True,
        "runtime_local_plan_id": local_plan.plan_id,
        "runtime_affected_task_count": len(affected_task_ids),
        "runtime_local_score": local_plan.metrics.get("game_total_score", local_plan.total_score),
    }
    return merged


def _blocked_cell_tuples(trigger: ReplanTrigger) -> set[tuple[int, int]]:
    raw = trigger.metadata.get("blocked_cells", trigger.metadata.get("blocked_position", []))
    values = raw if isinstance(raw, list) else [raw]
    blocked: set[tuple[int, int]] = set()
    for item in values:
        if isinstance(item, dict) and "x" in item and "y" in item:
            blocked.add((int(item["x"]), int(item["y"])))
    return blocked


def _rebuild_robot_schedules(plan: SchedulePlan) -> list[RobotTaskSequence]:
    grouped = defaultdict(list)
    for assignment in plan.assignments:
        grouped[assignment.robot_id].append(assignment)
    schedules = []
    for robot_id, assignments in grouped.items():
        assignments.sort(key=lambda item: (item.planned_start_time or 0, item.task_id))
        route = [step for item in assignments if item.path is not None for step in item.path.path]
        schedules.append(
            RobotTaskSequence(
                robot_id=robot_id,
                task_sequence=[item.task_id for item in assignments],
                planned_start_time=min((item.planned_start_time or 0) for item in assignments),
                planned_end_time=max((item.planned_end_time or (item.path.path[-1].t if item.path and item.path.path else 0)) for item in assignments),
                route=route,
                status="runtime_replanned",
            )
        )
    return schedules
