"""Dynamic replanning service for simulation events."""

from __future__ import annotations

import uuid
from copy import deepcopy
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from hmars.algorithms.mapf_prioritized import PrioritizedMAPFPlanner
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner
from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import Position, ReplanResult, RobotPath, RobotTaskSequence, SchedulePlan, Task, TaskWave, WarehouseState
from hmars.core.plan_fingerprints import (
    compare_execution_fingerprints,
    plan_fingerprint_layers,
    stamp_plan_fingerprints,
)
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
    movement_energy_rate_per_edge: float = 0.2
    idle_energy_rate_per_step: float = 0.0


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
            execution_start_time = _execution_start_time(trigger)
            impact = self.impact_analyzer.analyze(trigger, current_plan, runtime_store, remaining_tasks)
            remaining = {
                task.task_id: task
                for task in remaining_tasks
                if task.status != TaskStatus.COMPLETED
            }
            impact_task_ids = {
                task_id
                for task_id in impact.affected_task_ids
                if task_id in remaining
            }
            initial_task_ids = _expand_path_dependent_suffix(
                current_plan,
                impact_task_ids,
                set(remaining),
            )
            if not initial_task_ids:
                affected_egress_robot_ids = _active_terminal_egress_robot_ids(
                    current_plan,
                    runtime_store,
                    set(trigger.affected_robot_ids),
                    execution_start_time,
                )
                if affected_egress_robot_ids:
                    return self._replan_terminal_egress(
                        trigger,
                        current_state,
                        current_plan,
                        runtime_store,
                        affected_egress_robot_ids,
                        execution_start_time,
                    )
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=[],
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=current_plan.plan_id,
                    success=True,
                    explanation="Impact analysis found no unfinished task requiring a plan change.",
                    skipped=True,
                    skipped_reason="no_replan_required",
                    metadata={
                        "same_plan_id": True,
                        "local_replan": True,
                        "benign_skip": True,
                        "replan_outcome": "no_replan_required",
                        "impact": impact.__dict__,
                        "event_time_step": int(trigger.time_step),
                        "execution_start_time": execution_start_time,
                    },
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
            initial_robot_ids.update(
                str(remaining[task_id].assigned_robot_id)
                for task_id in initial_task_ids
                if remaining[task_id].pickup_done
                and remaining[task_id].assigned_robot_id in healthy_robot_ids
            )
            scopes = self._build_attempt_scopes(
                initial_task_ids,
                initial_robot_ids,
                current_plan,
                remaining,
                healthy_robot_ids,
            )
            attempt_trace: list[dict[str, object]] = []
            blocked_cells = _persistent_blocked_cells(trigger, runtime_store)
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
                    execution_start_time=execution_start_time,
                )
                attempt_trace.append(attempt["trace"])
                if attempt.get("new_plan") is None:
                    continue
                new_plan = attempt["new_plan"]
                local_plan = attempt["local_plan"]
                validation = attempt["validation"]
                affected_egress_robot_ids = sorted(
                    str(robot_id)
                    for robot_id in attempt.get(
                        "affected_egress_robot_ids",
                        [],
                    )
                    if str(robot_id).strip()
                )
                fingerprint_evidence = _fingerprint_comparison(
                    current_plan,
                    new_plan,
                )
                if fingerprint_evidence["fingerprint_comparison"] == "equal":
                    return ReplanResult(
                        replan_id=str(uuid.uuid4()),
                        reason=trigger.reason,
                        affected_tasks=sorted(task_ids),
                        old_plan_id=current_plan.plan_id,
                        new_plan_id=current_plan.plan_id,
                        success=True,
                        explanation=(
                            "The validated proposal was execution-equivalent "
                            "to the active plan; no runtime plan change was required."
                        ),
                        skipped=True,
                        skipped_reason="no_replan_required",
                        metadata={
                            "same_plan_id": True,
                            "benign_skip": True,
                            "replan_outcome": "no_replan_required",
                            "proposed_plan_id": new_plan.plan_id,
                            "scope_name": scope_name,
                            "affected_egress_robot_ids": (
                                affected_egress_robot_ids
                            ),
                            "attempt_trace": attempt_trace,
                            **fingerprint_evidence,
                        },
                    )
                if (
                    fingerprint_evidence["fingerprint_comparison"]
                    == "unverifiable"
                ):
                    return ReplanResult(
                        replan_id=str(uuid.uuid4()),
                        reason=trigger.reason,
                        affected_tasks=sorted(task_ids),
                        old_plan_id=current_plan.plan_id,
                        new_plan_id=None,
                        success=False,
                        explanation=(
                            "The proposal lacked a verifiable execution "
                            "fingerprint; the active plan was left unchanged "
                            "(fail-closed)."
                        ),
                        metadata={
                            "same_plan_id": True,
                            "replan_outcome": "fingerprint_unverifiable",
                            "proposed_plan_id": new_plan.plan_id,
                            "scope_name": scope_name,
                            "affected_egress_robot_ids": (
                                affected_egress_robot_ids
                            ),
                            "attempt_trace": attempt_trace,
                            **fingerprint_evidence,
                        },
                    )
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
                        "initial_impact_task_ids": sorted(impact_task_ids),
                        "path_dependency_task_ids": sorted(
                            initial_task_ids - impact_task_ids
                        ),
                        "local_plan_id": local_plan.plan_id,
                        "preserved_assignment_count": len(current_plan.assignments)
                        - len([item for item in current_plan.assignments if item.task_id in task_ids]),
                        "reservation_context": attempt["reservation_context"].to_metadata(),
                        "attempt_trace": attempt_trace,
                        "event_time_step": int(trigger.time_step),
                        "execution_start_time": execution_start_time,
                        "affected_egress_robot_ids": (
                            affected_egress_robot_ids
                        ),
                        **fingerprint_evidence,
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
                    "initial_impact_task_ids": sorted(impact_task_ids),
                    "path_dependency_task_ids": sorted(
                        initial_task_ids - impact_task_ids
                    ),
                    "excluded_faulted_robots": sorted(faulted),
                    "validation_feasible": False,
                    "global_fallback_enabled": self.config.enable_global_fallback,
                    "attempt_trace": attempt_trace,
                    "event_time_step": int(trigger.time_step),
                    "execution_start_time": execution_start_time,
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

    def _replan_terminal_egress(
        self,
        trigger: ReplanTrigger,
        current_state: WarehouseState,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        robot_ids: set[str],
        execution_start_time: int,
    ) -> ReplanResult:
        """Replace only future egress motion while preserving completed tasks."""

        blocked_cells = _persistent_blocked_cells(trigger, runtime_store)
        updated_map = deepcopy(current_state.warehouse_map)
        known_obstacles = {
            (int(position.x), int(position.y))
            for position in updated_map.obstacles
        }
        updated_map.obstacles.extend(
            Position(x=x, y=y)
            for x, y in sorted(blocked_cells - known_obstacles)
        )
        context = RuntimeReservationContext.build(
            current_plan,
            runtime_store,
            updated_map,
            current_state.chargers,
            affected_task_ids=set(),
            affected_egress_robot_ids=robot_ids,
            # RuntimeReservationContext.current_time is the last consumed
            # tick, while execution_start_time is the first tick that the
            # replacement may execute.  Passing the latter directly would
            # discard that first future sample from the retained suffix.
            current_time=_reservation_observed_time(execution_start_time),
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            horizon_padding=self.config.reservation_horizon_padding,
            minimum_horizon=execution_start_time + self.config.mapf_max_time,
        )
        table = context.reservation_table.clone()
        replacement = deepcopy(current_plan)
        schedules = {
            schedule.robot_id: schedule
            for schedule in replacement.robot_schedules
        }
        changed_ids: list[str] = []
        for robot_id in sorted(robot_ids):
            robot = runtime_store.get_robot(robot_id)
            schedule = schedules.get(robot_id)
            egress = schedule.terminal_egress if schedule is not None else None
            if (
                robot is None
                or schedule is None
                or egress is None
                or robot.status == RobotStatus.FAULT
                or robot.blocked
            ):
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=[],
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=None,
                    success=False,
                    explanation=(
                        "Terminal egress replanning was rejected because the "
                        "affected robot is unavailable or lacks a typed egress."
                    ),
                    metadata={
                        "terminal_egress_replan": True,
                        "affected_egress_robot_ids": sorted(robot_ids),
                        "execution_start_time": execution_start_time,
                    },
                )
            table.release_robot_future(robot_id, execution_start_time)
            planner = TimeExpandedAStarPlanner(
                updated_map,
                reservation_table=table,
                max_time=self.config.mapf_max_time,
                allow_wait=True,
            )
            steps = planner.plan_positions(
                robot_id,
                robot.position,
                egress.destination_position,
                start_time=execution_start_time,
                goal_hold_until=context.horizon,
            )
            movement_edges = _path_movement_edges(steps)
            egress.path = RobotPath(
                robot_id=robot_id,
                path=steps,
                distance=float(movement_edges),
                estimated_time=(
                    int(steps[-1].t) - int(steps[0].t) if steps else 0
                ),
            )
            egress.planned_start_time = int(steps[0].t)
            egress.planned_end_time = int(steps[-1].t)
            egress.hold_until = max(
                int(egress.hold_until or 0),
                int(context.horizon),
            )
            egress.expected_movement_edges = movement_edges
            egress.expected_energy_consumption = round(
                movement_edges * self.config.movement_energy_rate_per_edge,
                6,
            )
            egress.provenance = {
                **dict(egress.provenance),
                "runtime_replanned": True,
                "trigger_id": trigger.trigger_id,
                "event_id": trigger.event_id,
                "execution_start_time": execution_start_time,
            }
            schedule.route = [
                step
                for assignment in replacement.assignments
                if assignment.robot_id == robot_id and assignment.path is not None
                for step in assignment.path.path
            ] + deepcopy(steps)
            schedule.planned_end_time = int(egress.planned_end_time)
            table.reserve_path(egress.path)
            table.reserve_stationary_interval(
                robot_id,
                egress.destination_position,
                int(egress.planned_end_time) + 1,
                int(egress.hold_until),
            )
            changed_ids.append(egress.egress_id)

        replacement.plan_id = (
            f"{current_plan.plan_id}_egress_replan_t{execution_start_time}_"
            f"{str(uuid.uuid4())[:8]}"
        )
        replacement.metrics = {
            **replacement.metrics,
            "runtime_terminal_egress_replan": True,
            "runtime_terminal_egress_replan_count": int(
                replacement.metrics.get(
                    "runtime_terminal_egress_replan_count",
                    0,
                )
            ) + 1,
            "runtime_replanned_terminal_egress_ids": changed_ids,
        }
        stamp_plan_fingerprints(replacement)
        validation = self.safety_validator.validate(
            replacement,
            runtime_store,
            updated_map,
            current_state.chargers,
            current_time=_reservation_observed_time(execution_start_time),
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            movement_energy_rate_per_edge=self.config.movement_energy_rate_per_edge,
            idle_energy_rate_per_step=self.config.idle_energy_rate_per_step,
            execution_affected_task_ids=set(),
            execution_affected_robot_ids=set(robot_ids),
        )
        if not validation.feasible:
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=[],
                old_plan_id=current_plan.plan_id,
                new_plan_id=None,
                success=False,
                explanation="Terminal egress replacement failed merged-plan validation.",
                metadata={
                    "terminal_egress_replan": True,
                    "affected_egress_robot_ids": sorted(robot_ids),
                    "merged_plan_validation": validation.to_dict(),
                    "execution_start_time": execution_start_time,
                },
            )
        fingerprint_evidence = _fingerprint_comparison(
            current_plan,
            replacement,
        )
        if fingerprint_evidence["fingerprint_comparison"] == "equal":
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=[],
                old_plan_id=current_plan.plan_id,
                new_plan_id=current_plan.plan_id,
                success=True,
                explanation=(
                    "The terminal-egress proposal was execution-equivalent "
                    "to the active plan; no runtime plan change was required."
                ),
                skipped=True,
                skipped_reason="no_replan_required",
                metadata={
                    "terminal_egress_replan": True,
                    "benign_skip": True,
                    "replan_outcome": "no_replan_required",
                    "proposed_plan_id": replacement.plan_id,
                    "affected_egress_robot_ids": sorted(robot_ids),
                    **fingerprint_evidence,
                },
            )
        if fingerprint_evidence["fingerprint_comparison"] == "unverifiable":
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=[],
                old_plan_id=current_plan.plan_id,
                new_plan_id=None,
                success=False,
                explanation=(
                    "The terminal-egress proposal lacked a verifiable "
                    "execution fingerprint; the active plan was left "
                    "unchanged (fail-closed)."
                ),
                metadata={
                    "terminal_egress_replan": True,
                    "replan_outcome": "fingerprint_unverifiable",
                    "proposed_plan_id": replacement.plan_id,
                    "affected_egress_robot_ids": sorted(robot_ids),
                    **fingerprint_evidence,
                },
            )
        return ReplanResult(
            replan_id=str(uuid.uuid4()),
            reason=trigger.reason,
            affected_tasks=[],
            old_plan_id=current_plan.plan_id,
            new_plan_id=replacement.plan_id,
            success=True,
            explanation=(
                "Replanned only the affected terminal egress from the robot's "
                "observed position; completed task evidence was preserved."
            ),
            metadata={
                "terminal_egress_replan": True,
                "affected_egress_robot_ids": sorted(robot_ids),
                "replanned_terminal_egress_ids": changed_ids,
                "merged_plan_validation": validation.to_dict(),
                "event_time_step": int(trigger.time_step),
                "execution_start_time": execution_start_time,
                "reservation_context": context.to_metadata(),
                **fingerprint_evidence,
            },
            new_plan=replacement,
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
        execution_start_time: int,
    ) -> dict[str, object]:
        trace: dict[str, object] = {
            "attempt": attempt_index,
            "scope": scope_name,
            "task_count": len(task_ids),
            "robot_count": len(robot_ids),
            "task_ids": sorted(task_ids),
            "robot_ids": sorted(robot_ids),
            "accepted": False,
            "event_time_step": int(trigger.time_step),
            "execution_start_time": int(execution_start_time),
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
        required_robot_ids = {
            str(task.metadata["required_robot_id"])
            for task in runtime_tasks
            if isinstance(task.metadata, dict)
            and task.metadata.get("required_robot_id")
        }
        available_robot_ids = {robot.robot_id for robot in updated_state.robots}
        if not required_robot_ids.issubset(available_robot_ids):
            trace["rejected_reason"] = "carrying_robot_unavailable"
            trace["missing_required_robot_ids"] = sorted(
                required_robot_ids - available_robot_ids
            )
            return {"trace": trace}

        context = RuntimeReservationContext.build(
            current_plan,
            runtime_store,
            updated_state.warehouse_map,
            updated_state.chargers,
            affected_task_ids=task_ids,
            # A candidate robot may receive new work.  Its previous terminal
            # egress is a replaceable suffix, not an intermediate transfer to
            # be consumed and then silently dropped during merge.
            affected_egress_robot_ids=robot_ids,
            # The reservation context owns an inclusive observed tick and
            # retains samples strictly after it.  The runtime replanner owns
            # the half-open future beginning at execution_start_time.
            current_time=_reservation_observed_time(execution_start_time),
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            horizon_padding=self.config.reservation_horizon_padding,
            minimum_horizon=execution_start_time + self.config.mapf_max_time,
        )
        self._place_robots_at_calendar_tail(updated_state, context)
        pending_order_ids = {task.order_id for task in runtime_tasks}
        updated_state.orders = [
            order for order in updated_state.orders if order.order_id in pending_order_ids
        ]
        wave = TaskWave(
            wave_id=f"runtime_replan_{execution_start_time}_{attempt_index}",
            tasks=runtime_tasks,
            strategy=f"runtime_event_replan:{scope_name}",
            created_time=execution_start_time,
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
        # Allocation may use helper robots from the candidate scope, but only
        # robots that actually received local work may replace their terminal
        # egress.  Rebuild the retained calendar now that allocation is known,
        # so unused helpers keep both their egress and parked occupancy as
        # physical reservations during the authoritative MAPF pass.
        terminal_egress_replacement_robot_ids = (
            _terminal_egress_replacement_robot_ids(
                current_plan,
                local_plan,
                task_ids,
            )
        )
        context = RuntimeReservationContext.build(
            current_plan,
            runtime_store,
            updated_state.warehouse_map,
            updated_state.chargers,
            affected_task_ids=task_ids,
            affected_egress_robot_ids=(
                terminal_egress_replacement_robot_ids
            ),
            replanned_robot_ids={
                assignment.robot_id for assignment in local_plan.assignments
            },
            current_time=_reservation_observed_time(execution_start_time),
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            horizon_padding=self.config.reservation_horizon_padding,
            minimum_horizon=execution_start_time + self.config.mapf_max_time,
        )
        self._place_robots_at_calendar_tail(updated_state, context)
        # The general tool chain validates a standalone local plan.  Recompute
        # its paths against the retained global suffix before attempting merge.
        for assignment in local_plan.assignments:
            assignment.path = None
            # Keep the allocator's stable per-robot ordering hints.  MAPF
            # recomputes absolute times above ``start_time_floor`` but uses
            # these values to preserve the runtime task sequence.
        local_plan = PrioritizedMAPFPlanner(
            updated_state.warehouse_map,
            max_time=self.config.mapf_max_time,
            allow_wait=True,
            reservation_table=context.reservation_table,
            charger_id_reservations=context.charger_id_reservations,
            robot_available_time=context.robot_available_time,
            start_time_floor=execution_start_time,
            movement_energy_rate_per_edge=(
                self.config.movement_energy_rate_per_edge
            ),
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            chargers=updated_state.chargers,
        ).plan_for_assignments(local_plan, updated_state.robots, runtime_tasks)
        merged = _merge_local_plan(
            current_plan,
            local_plan,
            task_ids,
            execution_start_time,
            paths_are_absolute=True,
            scope_name=scope_name,
            terminal_egress_replacement_robot_ids=(
                terminal_egress_replacement_robot_ids
            ),
        )
        merged.metrics["runtime_replan_trigger_id"] = trigger.trigger_id
        merged.metrics["runtime_replan_event_time"] = int(trigger.time_step)
        merged.metrics["runtime_replan_time"] = execution_start_time
        merged.metrics["runtime_replan_execution_start_time"] = (
            execution_start_time
        )
        merged.metrics["runtime_replan_scope"] = scope_name
        merged.metrics["runtime_affected_task_ids"] = sorted(task_ids)
        merged.metrics["runtime_terminal_egress_replacement_robot_ids"] = (
            sorted(terminal_egress_replacement_robot_ids)
        )
        stamp_plan_fingerprints(merged)
        validation = self.safety_validator.validate(
            merged,
            runtime_store,
            updated_state.warehouse_map,
            updated_state.chargers,
            current_time=_reservation_observed_time(execution_start_time),
            blocked_cells=blocked_cells,
            terminal_dwell_steps=self.config.terminal_dwell_steps,
            movement_energy_rate_per_edge=(
                self.config.movement_energy_rate_per_edge
            ),
            idle_energy_rate_per_step=(
                self.config.idle_energy_rate_per_step
            ),
            execution_affected_task_ids=set(task_ids),
            execution_affected_robot_ids=set(
                terminal_egress_replacement_robot_ids
            ),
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
            "affected_egress_robot_ids": sorted(
                terminal_egress_replacement_robot_ids
            ),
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
                    deadline=max(
                        order.deadline,
                        _execution_start_time(trigger) + 1,
                    ),
                    metadata={
                        "order_type": order.order_type,
                        "runtime_replan": True,
                        "pickup_already_completed": runtime_task.pickup_done,
                        "required_robot_id": (
                            runtime_task.assigned_robot_id
                            if runtime_task.pickup_done
                            else None
                        ),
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
    scope_name: str = "local",
    terminal_egress_replacement_robot_ids: set[str] | None = None,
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
    merged.robot_schedules = _rebuild_robot_schedules(
        merged,
        current_plan=current_plan,
        local_plan=local,
        affected_task_ids=affected_task_ids,
        current_time=current_time,
        terminal_egress_replacement_robot_ids=(
            terminal_egress_replacement_robot_ids
        ),
    )
    current_service_times = _task_service_times(current_plan)
    local_service_times = _task_service_times(local)
    merged_service_times = {
        task_id: time_step
        for task_id, time_step in current_service_times.items()
        if task_id not in affected_task_ids
    }
    merged_service_times.update(local_service_times)
    current_service_end_times = _task_service_end_times(current_plan)
    local_service_end_times = _task_service_end_times(local)
    merged_service_end_times = {
        task_id: time_step
        for task_id, time_step in current_service_end_times.items()
        if task_id not in affected_task_ids
    }
    merged_service_end_times.update(local_service_end_times)
    scope_token = _replan_scope_token(scope_name)
    merged.plan_id = (
        f"{current_plan.plan_id}_{scope_token}_t{current_time}_"
        f"{str(uuid.uuid4())[:8]}"
    )
    merged.metrics = {
        **current_plan.metrics,
        "runtime_local_replan": scope_name in {"local", "expanded_local"},
        "runtime_global_replan": scope_name in {"global", "global_fallback"},
        "runtime_replan_scope": scope_name,
        "runtime_local_plan_id": local_plan.plan_id,
        "runtime_candidate_plan_id": local_plan.plan_id,
        "runtime_affected_task_count": len(affected_task_ids),
        "runtime_local_score": local_plan.metrics.get("game_total_score", local_plan.total_score),
        "runtime_local_planned_charging_action_count": sum(
            len(schedule.charging_actions)
            for schedule in local.robot_schedules
        ),
        "runtime_merged_charging_action_count": sum(
            len(schedule.charging_actions)
            for schedule in merged.robot_schedules
        ),
        "task_service_start_times": merged_service_times,
        "task_service_end_times": merged_service_end_times,
        "charging_action_task_bindings": _merged_charging_bindings(
            merged.robot_schedules,
            current_plan,
            local,
            affected_task_ids,
            current_time,
        ),
    }
    return stamp_plan_fingerprints(merged)


def _task_service_times(plan: SchedulePlan) -> dict[str, int]:
    """Return validated per-task service boundaries from MAPF metadata."""

    payload = (
        plan.metrics.get("task_service_start_times", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if not isinstance(payload, dict):
        return {}
    result: dict[str, int] = {}
    for task_id, value in payload.items():
        try:
            result[str(task_id)] = int(value)
        except (TypeError, ValueError):
            continue
    return result


def _task_service_end_times(plan: SchedulePlan) -> dict[str, int]:
    """Return delivery-completion ticks before post-service egress."""

    payload = (
        plan.metrics.get("task_service_end_times", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    if not isinstance(payload, dict):
        return {}
    result: dict[str, int] = {}
    for task_id, value in payload.items():
        try:
            result[str(task_id)] = int(value)
        except (TypeError, ValueError):
            continue
    return result


def _active_terminal_egress_robot_ids(
    plan: SchedulePlan,
    runtime_store: RuntimeStateStore,
    requested_robot_ids: set[str],
    execution_start_time: int,
) -> set[str]:
    """Return event-scoped robots whose future lifecycle path still exists."""

    result: set[str] = set()
    for schedule in plan.robot_schedules:
        egress = schedule.terminal_egress
        robot = runtime_store.get_robot(schedule.robot_id)
        if (
            egress is None
            or schedule.robot_id not in requested_robot_ids
            or robot is None
            or int(egress.planned_end_time) < int(execution_start_time)
        ):
            continue
        result.add(schedule.robot_id)
    return result


def _path_movement_edges(steps: list) -> int:
    return sum(
        abs(int(current.position.x) - int(previous.position.x))
        + abs(int(current.position.y) - int(previous.position.y))
        for previous, current in zip(steps, steps[1:])
    )


def _blocked_cell_tuples(trigger: ReplanTrigger) -> set[tuple[int, int]]:
    raw = trigger.metadata.get("blocked_cells", trigger.metadata.get("blocked_position", []))
    values = raw if isinstance(raw, list) else [raw]
    blocked: set[tuple[int, int]] = set()
    for item in values:
        if isinstance(item, dict) and "x" in item and "y" in item:
            blocked.add((int(item["x"]), int(item["y"])))
    return blocked


def _execution_start_time(trigger: ReplanTrigger) -> int:
    """Return the first not-yet-executed tick for a replan proposal.

    Simulation events are observed after the current tick has executed, while
    direct callers may invoke replanning before a tick.  The explicit metadata
    boundary preserves both call contracts without guessing from wall time.
    """

    raw = trigger.metadata.get("execution_start_time", trigger.time_step)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = int(trigger.time_step)
    return max(int(trigger.time_step), value)


def _reservation_observed_time(execution_start_time: int) -> int:
    """Translate the first future tick to the last consumed reservation tick."""

    return int(execution_start_time) - 1


def _persistent_blocked_cells(
    trigger: ReplanTrigger,
    runtime_store: RuntimeStateStore,
) -> set[tuple[int, int]]:
    """Combine the current event with every earlier un-cleared aisle closure."""

    return set(runtime_store.blocked_cells) | _blocked_cell_tuples(trigger)


def _expand_path_dependent_suffix(
    plan: SchedulePlan,
    affected_task_ids: set[str],
    remaining_task_ids: set[str],
) -> set[str]:
    """Include every downstream path that depends on a removed hand-off.

    A MAPF assignment path begins at the preceding assignment's terminal
    position.  Replanning only an intermediate task while retaining later
    paths therefore creates a physical teleport even when the later task's
    robot identity is unchanged.  The smallest safe closure is the remaining
    suffix on each robot from its earliest affected assignment.
    """

    expanded = set(affected_task_ids) & set(remaining_task_ids)
    grouped: dict[str, list] = defaultdict(list)
    for assignment in plan.assignments:
        if assignment.task_id in remaining_task_ids:
            grouped[assignment.robot_id].append(assignment)
    for assignments in grouped.values():
        ordered = sorted(
            assignments,
            key=lambda item: (
                int(item.planned_start_time or 0),
                int(item.planned_end_time or item.planned_start_time or 0),
                item.task_id,
            ),
        )
        affected_indices = [
            index
            for index, assignment in enumerate(ordered)
            if assignment.task_id in expanded
        ]
        if affected_indices:
            expanded.update(
                assignment.task_id
                for assignment in ordered[min(affected_indices) :]
            )
    return expanded


def _replan_scope_token(scope_name: str) -> str:
    """Return an auditable plan-id token without mislabelling global work."""

    return {
        "local": "local_replan",
        "expanded_local": "expanded_local_replan",
        "global": "global_replan",
        "global_fallback": "global_fallback_replan",
    }.get(scope_name, "runtime_replan")


def _terminal_egress_replacement_robot_ids(
    current_plan: SchedulePlan,
    local_plan: SchedulePlan,
    affected_task_ids: set[str],
) -> set[str]:
    """Return both sides of any task transfer for egress replacement.

    Looking only at robots in the new local plan misses a source robot when
    its terminal task is transferred to a helper. Its old terminal egress is
    then retained even though ``after_task_id`` no longer belongs to it. The
    authoritative replacement set therefore contains the original owner when
    its terminal task moved, plus every new owner of affected work. An old
    owner whose egress follows an unaffected task remains reserved.
    """

    original_owners = {
        schedule.robot_id
        for schedule in current_plan.robot_schedules
        if schedule.terminal_egress is not None
        and schedule.terminal_egress.after_task_id in affected_task_ids
    }
    proposed_owners = {
        assignment.robot_id
        for assignment in local_plan.assignments
        if assignment.task_id in affected_task_ids
    }
    return original_owners | proposed_owners


def _fingerprint_comparison(
    current_plan: SchedulePlan,
    proposed_plan: SchedulePlan,
) -> dict[str, object]:
    """Return auditable evidence for an executable-change decision."""

    before = plan_fingerprint_layers(current_plan)
    after = plan_fingerprint_layers(proposed_plan)
    old_execution = before["execution_fingerprint"]
    new_execution = after["execution_fingerprint"]
    comparison = compare_execution_fingerprints(
        current_plan,
        proposed_plan,
    )
    return {
        "old_schedule_fingerprint": before["schedule_fingerprint"],
        "new_schedule_fingerprint": after["schedule_fingerprint"],
        "old_path_fingerprint": before["path_fingerprint"],
        "new_path_fingerprint": after["path_fingerprint"],
        "old_execution_fingerprint": old_execution,
        "new_execution_fingerprint": new_execution,
        "fingerprint_comparison": comparison,
        "fingerprint_verifiable": comparison != "unverifiable",
        "execution_changed": comparison == "changed",
    }


def _rebuild_robot_schedules(
    plan: SchedulePlan,
    *,
    current_plan: SchedulePlan | None = None,
    local_plan: SchedulePlan | None = None,
    affected_task_ids: set[str] | None = None,
    current_time: int = 0,
    terminal_egress_replacement_robot_ids: set[str] | None = None,
) -> list[RobotTaskSequence]:
    """Rebuild routes without silently dropping planned energy actions."""

    affected = set(affected_task_ids or ())
    grouped = defaultdict(list)
    for assignment in plan.assignments:
        grouped[assignment.robot_id].append(assignment)
    current_schedules = {
        schedule.robot_id: schedule
        for schedule in (current_plan.robot_schedules if current_plan else [])
    }
    local_schedules = {
        schedule.robot_id: schedule
        for schedule in (local_plan.robot_schedules if local_plan else [])
    }
    local_robot_ids = {
        assignment.robot_id
        for assignment in (local_plan.assignments if local_plan else [])
    }
    egress_replacement_robot_ids = set(
        local_robot_ids
        if terminal_egress_replacement_robot_ids is None
        else terminal_egress_replacement_robot_ids
    )
    ongoing_charge_robot_ids = {
        robot_id
        for robot_id, schedule in current_schedules.items()
        if any(
            int(action.planned_start_time) <= int(current_time)
            < int(action.planned_end_time)
            for action in schedule.charging_actions
        )
    }
    terminal_egress_robot_ids = {
        robot_id
        for robot_id, schedule in {**current_schedules, **local_schedules}.items()
        if schedule.terminal_egress is not None
        and int(schedule.terminal_egress.planned_end_time) >= int(current_time)
    }
    schedule_robot_ids = (
        set(grouped) | ongoing_charge_robot_ids | terminal_egress_robot_ids
    )
    schedules = []
    for robot_id in sorted(schedule_robot_ids):
        assignments = grouped.get(robot_id, [])
        assignments.sort(key=lambda item: (item.planned_start_time or 0, item.task_id))
        route = [step for item in assignments if item.path is not None for step in item.path.path]
        current_schedule = current_schedules.get(robot_id)
        local_schedule = local_schedules.get(robot_id)
        actions = _merge_charging_actions(
            robot_id,
            current_schedule,
            local_schedule,
            current_plan,
            affected,
            current_time,
            robot_id in local_robot_ids,
        )
        battery_curve = _merge_battery_curve(
            current_schedule,
            local_schedule,
            current_time,
            robot_id in local_robot_ids,
        )
        terminal_egress = _merge_terminal_egress(
            current_schedule,
            local_schedule,
            affected,
            current_time,
            robot_id in egress_replacement_robot_ids,
        )
        if terminal_egress is not None:
            route.extend(deepcopy(terminal_egress.path.path))
        interval_ends = [
            *(
                int(
                    item.planned_end_time
                    or (
                        item.path.path[-1].t
                        if item.path and item.path.path
                        else 0
                    )
                )
                for item in assignments
            ),
            *(int(action.planned_end_time) for action in actions),
        ]
        if terminal_egress is not None:
            interval_ends.append(int(terminal_egress.planned_end_time))
        schedules.append(
            RobotTaskSequence(
                robot_id=robot_id,
                task_sequence=[item.task_id for item in assignments],
                planned_start_time=(
                    min((item.planned_start_time or 0) for item in assignments)
                    if assignments
                    else min(
                        (action.planned_start_time for action in actions),
                        default=current_time,
                    )
                ),
                planned_end_time=max(interval_ends, default=current_time),
                battery_curve=battery_curve,
                charging_actions=actions,
                terminal_egress=terminal_egress,
                route=route,
                status=(
                    "runtime_charging_continuation"
                    if not assignments and actions
                    else "runtime_terminal_egress_continuation"
                    if not assignments and terminal_egress is not None
                    else "runtime_replanned"
                ),
            )
        )
    return schedules


def _merge_terminal_egress(
    current_schedule: RobotTaskSequence | None,
    local_schedule: RobotTaskSequence | None,
    affected_task_ids: set[str],
    current_time: int,
    replacement_required: bool,
):
    """Select one authoritative future terminal lifecycle segment."""

    current = (
        deepcopy(current_schedule.terminal_egress)
        if current_schedule is not None
        else None
    )
    local = (
        deepcopy(local_schedule.terminal_egress)
        if local_schedule is not None
        else None
    )
    if replacement_required and local is not None:
        return local
    if current is None:
        return local
    if (
        replacement_required
        and current.after_task_id in affected_task_ids
        and int(current.planned_end_time) > int(current_time)
    ):
        return local
    return current


def _merge_charging_actions(
    robot_id: str,
    current_schedule: RobotTaskSequence | None,
    local_schedule: RobotTaskSequence | None,
    current_plan: SchedulePlan | None,
    affected_task_ids: set[str],
    current_time: int,
    locally_replanned: bool,
) -> list:
    """Carry history, unaffected future actions, and new local actions."""

    selected = []
    current_actions = list(current_schedule.charging_actions) if current_schedule else []
    current_targets = _binding_targets(current_plan, robot_id)
    for index, action in enumerate(current_actions):
        target = str(action.anchor_task_id or "").strip() or current_targets.get(
            index
        )
        if (
            not locally_replanned
            or int(action.planned_end_time) <= int(current_time)
            or target not in affected_task_ids
        ):
            selected.append(deepcopy(action))
    if local_schedule is not None:
        selected.extend(deepcopy(local_schedule.charging_actions))

    deduplicated = {}
    for action in selected:
        key = _charging_action_key(action)
        deduplicated.setdefault(key, action)
    return sorted(
        deduplicated.values(),
        key=lambda action: (
            int(action.planned_start_time),
            int(action.planned_end_time),
        ),
    )


def _merge_battery_curve(
    current_schedule: RobotTaskSequence | None,
    local_schedule: RobotTaskSequence | None,
    current_time: int,
    locally_replanned: bool,
) -> list:
    current_points = list(current_schedule.battery_curve) if current_schedule else []
    if not locally_replanned:
        return deepcopy(current_points)
    points = [
        deepcopy(point)
        for point in current_points
        if int(point.time_step) <= int(current_time)
    ]
    if local_schedule is not None:
        points.extend(
            deepcopy(point)
            for point in local_schedule.battery_curve
            if int(point.time_step) >= int(current_time)
        )
    unique = {}
    for point in points:
        unique[(int(point.time_step), str(point.source))] = point
    return [unique[key] for key in sorted(unique)]


def _binding_targets(
    plan: SchedulePlan | None,
    robot_id: str,
) -> dict[int, str]:
    if plan is None:
        return {}
    payload = (
        plan.metrics.get("charging_action_task_bindings", {})
        if isinstance(plan.metrics, dict)
        else {}
    )
    rows = payload.get(robot_id, []) if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        rows = []
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            result[int(row.get("action_index"))] = str(row.get("task_id"))
        except (TypeError, ValueError):
            continue
    schedule = next(
        (
            item
            for item in plan.robot_schedules
            if item.robot_id == robot_id
        ),
        None,
    )
    if schedule is not None:
        for index, action in enumerate(schedule.charging_actions):
            explicit_anchor = str(action.anchor_task_id or "").strip()
            if explicit_anchor:
                result[index] = explicit_anchor
    return result


def _merged_charging_bindings(
    schedules: list[RobotTaskSequence],
    current_plan: SchedulePlan,
    local_plan: SchedulePlan,
    affected_task_ids: set[str],
    current_time: int,
) -> dict[str, list[dict[str, object]]]:
    """Rebind merged action indices to retained or replanned task boundaries."""

    local_targets = _action_target_by_key(local_plan)
    current_targets = _action_target_by_key(current_plan)
    result: dict[str, list[dict[str, object]]] = {}
    assignments_by_robot = defaultdict(list)
    for assignment in local_plan.assignments:
        assignments_by_robot[assignment.robot_id].append(assignment.task_id)
    for schedule in schedules:
        fallback_tasks = assignments_by_robot.get(schedule.robot_id, [])
        for index, action in enumerate(schedule.charging_actions):
            key = (schedule.robot_id, _charging_action_key(action))
            retained_target = current_targets.get(key)
            local_target = local_targets.get(key)
            explicit_anchor = str(action.anchor_task_id or "").strip()
            target = explicit_anchor or None
            if target is not None:
                binding_source = "explicit_anchor_task_id"
            elif retained_target is not None and retained_target not in affected_task_ids:
                target = retained_target
                binding_source = "runtime_merge"
            elif local_target is not None:
                target = local_target
                binding_source = "runtime_merge"
            elif retained_target is not None:
                target = retained_target
                binding_source = "runtime_merge"
            if target is None and fallback_tasks:
                target = fallback_tasks[min(index, len(fallback_tasks) - 1)]
                binding_source = "runtime_merge"
            if target is None and schedule.task_sequence:
                target = schedule.task_sequence[0]
                binding_source = "runtime_merge"
            if target is None:
                continue
            result.setdefault(schedule.robot_id, []).append(
                {
                    "action_index": index,
                    "task_id": target,
                    "binding_source": binding_source,
                }
            )
    return result


def _action_target_by_key(
    plan: SchedulePlan,
) -> dict[tuple[str, tuple[object, ...]], str]:
    """Resolve persistent charge bindings by physical action identity."""

    result: dict[tuple[str, tuple[object, ...]], str] = {}
    schedules = {schedule.robot_id: schedule for schedule in plan.robot_schedules}
    for robot_id, targets in (
        (robot_id, _binding_targets(plan, robot_id))
        for robot_id in schedules
    ):
        actions = schedules[robot_id].charging_actions
        for index, action in enumerate(actions):
            task_id = str(action.anchor_task_id or "").strip() or targets.get(
                index
            )
            if task_id:
                result[(robot_id, _charging_action_key(action))] = str(task_id)
    return result


def _charging_action_key(action) -> tuple[object, ...]:
    position = action.charging_position
    return (
        int(action.planned_start_time),
        int(action.planned_end_time),
        int(position.x) if position is not None else None,
        int(position.y) if position is not None else None,
        round(float(action.battery_before), 4),
        round(float(action.battery_after), 4),
        str(action.charger_id).strip()
        if action.charger_id is not None
        else None,
        str(action.anchor_task_id or "").strip() or None,
    )
