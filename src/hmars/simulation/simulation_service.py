"""Unified simulation service for executing SchedulePlan values."""

from __future__ import annotations

import uuid
import time
from copy import deepcopy
from dataclasses import asdict, dataclass

from hmars.core.enums import EventType, OrderStatus, OrderType, TaskStatus
from hmars.core.models import Order, ReplanResult, SchedulePlan, WarehouseState
from hmars.simulation.event_handlers import EventHandler
from hmars.simulation.event_injector import EventInjector
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.replan_service import ReplanService
from hmars.simulation.quality import SimulationQualityGate, build_simulation_quality_report
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.runtime_state import RuntimeStateBuilder, RuntimeStateStore
from hmars.simulation.schemas import RuntimeTaskState, SimulationRunResult
from hmars.simulation.simulation_clock import SimulationClock
from hmars.simulation.simulation_metrics import SimulationMetricsCalculator
from hmars.simulation.simulation_report import SimulationReportBuilder


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for simulation execution."""

    start_time: int = 0
    end_time: int | None = None
    battery_consumption_per_step: float = 0.2
    enable_event_injection: bool = True
    enable_replanning: bool = True
    save_frames: bool = True
    max_replans: int = 3


class SimulationService:
    """Execute a plan, inject events, trigger replans, and collect timeline frames."""

    def __init__(self, config: SimulationConfig | None = None):
        """Create simulation service."""

        self.config = config or SimulationConfig()

    def run(self, state: WarehouseState, plan: SchedulePlan) -> SimulationRunResult:
        """Run simulation for a plan."""

        runtime_state = deepcopy(state)
        effective_end_time = derive_simulation_end_time(plan, self.config.end_time, self.config.start_time)
        clock = SimulationClock(self.config.start_time, effective_end_time)
        builder = RuntimeStateBuilder()
        runtime_store = RuntimeStateStore(
            builder.build_robot_states(runtime_state, plan),
            builder.build_task_states(plan, runtime_state),
            active_plan=plan,
        )
        injector = EventInjector(runtime_state.events if self.config.enable_event_injection else [])
        handler = EventHandler()
        engine = ExecutionEngine(self.config.battery_consumption_per_step)
        replan_service = ReplanService()
        current_plan = plan
        frames = []
        injected = []
        triggers = []
        replans = []
        replan_time_seconds = 0.0
        early_stop_reason = "horizon_reached"
        while not clock.is_finished():
            time_step = clock.tick()
            notes = engine.step(time_step, current_plan, runtime_store)
            active_events = injector.get_events_at(time_step)
            for event in active_events:
                if event.event_type == EventType.URGENT_ORDER_INSERTED:
                    self._add_urgent_runtime_task(runtime_state, runtime_store, event, time_step)
                result = handler.handle_event(event, runtime_store, current_plan)
                injected.append(result)
                trigger = handler.should_trigger_replan(event, result)
                if trigger:
                    triggers.append(trigger)
                    if self.config.enable_replanning and len(replans) < self.config.max_replans:
                        remaining = [task for task in runtime_store.tasks.values() if task.status != TaskStatus.COMPLETED]
                        replan_started = time.perf_counter()
                        replan_result = replan_service.replan(trigger, runtime_state, current_plan, runtime_store, remaining)
                        duration = time.perf_counter() - replan_started
                        replan_time_seconds += duration
                        replan_result.metadata["duration_seconds"] = round(duration, 4)
                        applied = bool(replan_result.success and replan_result.new_plan is not None)
                        if applied:
                            current_plan = replan_result.new_plan
                            effective_end_time = max(
                                effective_end_time,
                                derive_simulation_end_time(current_plan, start_time=time_step),
                            )
                            clock.end_time = effective_end_time
                            runtime_store.apply_plan(
                                current_plan,
                                time_step,
                                affected_task_ids=set(replan_result.affected_tasks),
                            )
                        replan_result.metadata["execution_plan_applied"] = applied
                        replan_result.metadata["time_step"] = time_step
                        replans.append(replan_result)
                        for task in remaining:
                            task.replanned = True
                    elif not self.config.enable_replanning:
                        replans.append(
                            ReplanResult(
                                replan_id=str(uuid.uuid4()),
                                reason=trigger.reason,
                                affected_tasks=trigger.affected_task_ids,
                                old_plan_id=current_plan.plan_id,
                                new_plan_id=current_plan.plan_id,
                                success=False,
                                explanation="Skipped replanning because simulation replanning is disabled.",
                                skipped=True,
                                skipped_reason="replanning_disabled",
                                metadata={"event_id": trigger.event_id, "time_step": trigger.time_step},
                            )
                        )
                    else:
                        replans.append(
                            ReplanResult(
                                replan_id=str(uuid.uuid4()),
                                reason=trigger.reason,
                                affected_tasks=trigger.affected_task_ids,
                                old_plan_id=current_plan.plan_id,
                                new_plan_id=current_plan.plan_id,
                                success=False,
                                explanation="Skipped replanning because max_replans was reached.",
                                skipped=True,
                                skipped_reason="max_replans_reached",
                                metadata={"event_id": trigger.event_id, "time_step": trigger.time_step, "max_replans": self.config.max_replans},
                            )
                        )
            frames.append(runtime_store.snapshot(time_step, active_events=active_events, notes=notes, plan_id=current_plan.plan_id))
            if runtime_store.tasks and all(task.status == TaskStatus.COMPLETED for task in runtime_store.tasks.values()):
                early_stop_reason = "all_tasks_completed"
                break
        metrics = SimulationMetricsCalculator().calculate(frames, plan, replans)
        metrics.update(
            {
                "effective_end_time": effective_end_time,
                "requested_end_time": self.config.end_time,
                "early_stop_reason": early_stop_reason,
                "replan_time_seconds": round(replan_time_seconds, 4),
            }
        )
        runtime_conflict_report = RuntimeConflictAnalyzer(
            runtime_state.warehouse_map,
            runtime_state.chargers,
        ).analyze(frames)
        conflict_payload = runtime_conflict_report.to_dict()
        metrics.update(
            {
                "runtime_collision_events": conflict_payload["runtime_collision_events"],
                "edge_swap_events": conflict_payload["edge_swap_events"],
                "shared_resource_waits": conflict_payload["shared_resource_waits"],
                "congestion_exposure_samples": conflict_payload["congestion_exposure_samples"],
                "proximity_warnings": conflict_payload["proximity_warnings"],
                "duplicate_frame_samples_removed": conflict_payload["duplicate_frame_samples_removed"],
                "legacy_collision_sample_count": conflict_payload["legacy_collision_sample_count"],
                "collision_count": conflict_payload["collision_count"],
                "collision_count_deprecated": True,
            }
        )
        completed = [task.task_id for task in runtime_store.tasks.values() if task.status == TaskStatus.COMPLETED]
        failed = [task.task_id for task in runtime_store.tasks.values() if task.status == TaskStatus.FAILED]
        result = SimulationRunResult(
            simulation_id=str(uuid.uuid4()),
            initial_plan_id=plan.plan_id,
            final_plan_id=current_plan.plan_id,
            frames=frames if self.config.save_frames else frames[-1:],
            injected_events=injected,
            replan_triggers=triggers,
            replan_results=replans,
            completed_tasks=completed,
            failed_tasks=failed,
            metrics=metrics,
            task_metrics=dict(metrics.get("task_metrics", {})),
            deadline_metrics=dict(metrics.get("deadline_metrics", {})),
            energy_metrics=dict(metrics.get("energy_metrics", {})),
            runtime_conflict_report=conflict_payload,
        )
        quality_report = build_simulation_quality_report(
            frames,
            sum(
                bool(
                    item.success
                    and isinstance(item.metadata, dict)
                    and item.metadata.get("execution_plan_applied") is True
                )
                for item in replans
            ),
            len(replans),
            runtime_conflict_report,
            metrics,
        )
        result.quality_report = asdict(quality_report)
        result.quality_gate = SimulationQualityGate().evaluate(quality_report)
        result.metrics["simulation_quality_accepted"] = result.quality_gate["accepted"]
        result.metrics["return_to_optimization"] = result.quality_gate["return_to_optimization"]
        result.report = SimulationReportBuilder().build_report(result)
        return result
    @staticmethod
    def _add_urgent_runtime_task(
        state: WarehouseState,
        runtime_store: RuntimeStateStore,
        event,
        time_step: int,
    ) -> None:
        """Materialize an urgent-order event as an executable runtime task."""

        order_id = str(event.target_id or f"urgent_order_{event.event_id}")
        task_id = f"task_{order_id}"
        if runtime_store.get_task(task_id) is not None:
            return
        item_id = str(event.payload.get("item_id", ""))
        item = next((candidate for candidate in state.items if candidate.item_id == item_id), None)
        shelf = next((candidate for candidate in state.shelves if item_id in candidate.item_ids), None)
        if shelf is None or not state.warehouse_map.delivery_points:
            return
        order = Order(
            order_id=order_id,
            item_id=item_id,
            shelf_id=shelf.shelf_id,
            pickup_location=deepcopy(shelf.position),
            delivery_location=deepcopy(state.warehouse_map.delivery_points[0]),
            priority=int(event.payload.get("priority", 9)),
            deadline=time_step + int(event.payload.get("deadline_window", 60)),
            weight=float(item.weight if item is not None else 1.0),
            order_type=OrderType.URGENT,
            status=OrderStatus.PENDING,
            created_time=time_step,
        )
        state.orders.append(order)
        runtime_store.update_task(
            RuntimeTaskState(
                task_id=task_id,
                order_id=order_id,
                assigned_robot_id=None,
                status=TaskStatus.CREATED,
                phase="urgent_inserted",
                pickup_location=deepcopy(order.pickup_location),
                delivery_location=deepcopy(order.delivery_location),
                metadata={"event_id": event.event_id, "urgent": True, "deadline": order.deadline},
            )
        )


def derive_simulation_end_time(
    plan: SchedulePlan,
    requested_end_time: int | None = None,
    start_time: int = 0,
) -> int:
    """Derive a horizon that always covers the final planned task completion."""

    values = [int(start_time)]
    values.extend(int(item.planned_end_time) for item in plan.task_records if item.planned_end_time is not None)
    values.extend(int(item.planned_end_time) for item in plan.robot_schedules if item.planned_end_time is not None)
    for assignment in plan.assignments:
        if assignment.planned_end_time is not None:
            values.append(int(assignment.planned_end_time))
        if assignment.path and assignment.path.path:
            values.append(max(int(step.t) for step in assignment.path.path))
    for key in ("estimated_completion_time", "global_makespan", "makespan"):
        value = plan.metrics.get(key)
        if isinstance(value, int | float):
            values.append(int(value))
    planned_horizon = max(values)
    return max(planned_horizon, int(requested_end_time)) if requested_end_time is not None else planned_horizon
