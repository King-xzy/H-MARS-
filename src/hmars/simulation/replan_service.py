"""Dynamic replanning service for simulation events."""

from __future__ import annotations

import uuid
from copy import deepcopy
from collections import defaultdict

from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import ReplanResult, RobotTaskSequence, SchedulePlan, Task, TaskWave, WarehouseState
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.mcp_tools.tool_registry import create_default_registry
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeTaskState
from hmars.simulation.impact_analyzer import ImpactAnalyzer


class ReplanService:
    """Approximate replanning using existing MCP tool chain."""

    def __init__(self, impact_analyzer: ImpactAnalyzer | None = None, deep_evaluation_top_k: int = 2):
        """Create replanning service."""

        self.impact_analyzer = impact_analyzer or ImpactAnalyzer()
        self.deep_evaluation_top_k = max(1, int(deep_evaluation_top_k))

    def replan(
        self,
        trigger: ReplanTrigger,
        current_state: WarehouseState,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        remaining_tasks: list[RuntimeTaskState],
    ) -> ReplanResult:
        """Run existing tool chain for a new candidate plan."""

        try:
            impact = self.impact_analyzer.analyze(trigger, current_plan, runtime_store, remaining_tasks)
            scoped_tasks = [task for task in remaining_tasks if task.task_id in impact.affected_task_ids]
            if not scoped_tasks:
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
            updated_state = deepcopy(current_state)
            faulted = {
                robot.robot_id
                for robot in runtime_store.robots.values()
                if robot.status == RobotStatus.FAULT or robot.blocked
            }
            available_robots = []
            for robot in updated_state.robots:
                runtime_robot = runtime_store.get_robot(robot.robot_id)
                if robot.robot_id in faulted or runtime_robot is None or robot.robot_id not in impact.candidate_robot_ids:
                    continue
                robot.position = deepcopy(runtime_robot.position)
                robot.battery = runtime_robot.battery
                robot.status = RobotStatus.IDLE
                robot.assigned_task_id = None
                available_robots.append(robot)
            updated_state.robots = available_robots
            pending = [task.task_id for task in scoped_tasks]
            if not pending:
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=[],
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=current_plan.plan_id,
                    success=True,
                    explanation="No remaining tasks require replanning.",
                    metadata={"same_plan_id": True, "note": "No pending runtime tasks were available for a new plan."},
                )
            if not updated_state.robots:
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=pending,
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=None,
                    success=False,
                    explanation="No available robots after runtime exclusions.",
                )
            blocked_cells = trigger.metadata.get("blocked_cells", trigger.metadata.get("blocked_position", []))
            for item in blocked_cells if isinstance(blocked_cells, list) else [blocked_cells]:
                if isinstance(item, dict):
                    from hmars.core.models import Position

                    position = Position(x=int(item["x"]), y=int(item["y"]))
                    if position not in updated_state.warehouse_map.obstacles:
                        updated_state.warehouse_map.obstacles.append(position)
            charger_id = trigger.metadata.get("charger_id")
            for charger in updated_state.chargers:
                if charger.charger_id == charger_id:
                    charger.status = ChargerStatus.OCCUPIED

            orders_by_id = {order.order_id: order for order in updated_state.orders}
            runtime_tasks: list[Task] = []
            for runtime_task in scoped_tasks:
                order = orders_by_id.get(str(runtime_task.order_id))
                if order is None or runtime_task.pickup_location is None or runtime_task.delivery_location is None:
                    continue
                runtime_tasks.append(
                    Task(
                        task_id=runtime_task.task_id,
                        order_id=order.order_id,
                        pickup_location=runtime_task.pickup_location,
                        delivery_location=runtime_task.delivery_location,
                        required_payload=order.weight,
                        priority=order.priority,
                        deadline=max(order.deadline, trigger.time_step + 1),
                        metadata={"order_type": order.order_type, "runtime_replan": True},
                    )
                )
            if not runtime_tasks:
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=pending,
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=None,
                    success=False,
                    explanation="Runtime tasks could not be reconstructed from the active warehouse state.",
                )
            pending_order_ids = {task.order_id for task in runtime_tasks}
            updated_state.orders = [order for order in updated_state.orders if order.order_id in pending_order_ids]
            wave = TaskWave(
                wave_id=f"runtime_replan_{trigger.time_step}",
                tasks=runtime_tasks,
                strategy="runtime_event_replan",
                created_time=trigger.time_step,
                metadata={"trigger_id": trigger.trigger_id, "event_id": trigger.event_id},
            )
            result = ToolChainRunner(create_default_registry("data/sample")).run_full_scheduling_chain(
                "data/sample",
                deep_evaluation_top_k=self.deep_evaluation_top_k,
                optimization_profile={
                    "run_id": trigger.trigger_id,
                    "optimization_round": 1,
                    "save_artifacts": False,
                    "deep_evaluation_top_k": self.deep_evaluation_top_k,
                },
                warehouse_state=updated_state.model_dump(mode="json"),
                task_waves=[wave.model_dump(mode="json")],
            )
            if not result.get("success") or not result.get("best_plan"):
                return ReplanResult(
                    replan_id=str(uuid.uuid4()),
                    reason=trigger.reason,
                    affected_tasks=pending,
                    old_plan_id=current_plan.plan_id,
                    new_plan_id=None,
                    success=False,
                    explanation=f"Tool-chain replanning failed: {result.get('failed_tool_name')}",
                )
            local_plan = SchedulePlan(**result["best_plan"])
            new_plan = _merge_local_plan(current_plan, local_plan, set(pending), trigger.time_step)
            new_plan.metrics["runtime_replan_trigger_id"] = trigger.trigger_id
            new_plan.metrics["runtime_replan_time"] = trigger.time_step
            new_plan_id = new_plan.plan_id
            same_plan = False
            explanation = (
                f"Replanning used runtime robot positions, batteries, pending tasks, blocked cells, and charger state; "
                f"excluded faulted robots: {sorted(faulted)}."
            )
            validation_feasible = bool(local_plan.metrics.get("hard_constraint_feasible", True))
            if not validation_feasible:
                explanation += " Candidate was generated but failed hard-constraint validation and was not applied."
            return ReplanResult(
                replan_id=str(uuid.uuid4()),
                reason=trigger.reason,
                affected_tasks=pending,
                old_plan_id=current_plan.plan_id,
                new_plan_id=new_plan_id,
                success=validation_feasible,
                explanation=explanation,
                metadata={
                    "same_plan_id": same_plan,
                    "excluded_faulted_robots": sorted(faulted),
                    "runtime_task_count": len(runtime_tasks),
                    "validation_feasible": validation_feasible,
                    "local_replan": True,
                    "impact": impact.__dict__,
                    "local_plan_id": local_plan.plan_id,
                    "preserved_assignment_count": len(current_plan.assignments) - len(
                        [item for item in current_plan.assignments if item.task_id in set(pending)]
                    ),
                },
                new_plan=new_plan,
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


def _merge_local_plan(
    current_plan: SchedulePlan,
    local_plan: SchedulePlan,
    affected_task_ids: set[str],
    current_time: int,
) -> SchedulePlan:
    """Merge validated local assignments while preserving unaffected global work."""

    merged = deepcopy(current_plan)
    local = deepcopy(local_plan)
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
