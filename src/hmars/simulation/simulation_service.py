"""Unified simulation service for executing SchedulePlan values."""

from __future__ import annotations

import uuid
import time
from copy import deepcopy
from dataclasses import asdict, dataclass

from hmars.core.enums import EventType, OrderStatus, OrderType, TaskStatus
from hmars.core.models import (
    Order,
    Position,
    ReplanResult,
    SchedulePlan,
    WarehouseState,
)
from hmars.core.plan_fingerprints import (
    compare_execution_fingerprints,
    plan_fingerprint_layers,
)
from hmars.simulation.event_handlers import EventHandler
from hmars.simulation.event_injector import EventInjector
from hmars.simulation.execution_engine import ExecutionEngine
from hmars.simulation.replan_service import ReplanConfig, ReplanService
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
    idle_battery_consumption_per_step: float = 0.0
    enable_event_injection: bool = True
    enable_replanning: bool = True
    save_frames: bool = True
    max_replans: int = 3
    replan_policy: str = "adaptive_safe"
    max_scope_expansions: int = 1
    enable_global_fallback: bool = True
    terminal_dwell_steps: int = 2
    ignore_future_events: bool = False


class SimulationService:
    """Execute a plan, inject events, trigger replans, and collect timeline frames."""

    def __init__(self, config: SimulationConfig | None = None):
        """Create simulation service."""

        self.config = config or SimulationConfig()

    def run(self, state: WarehouseState, plan: SchedulePlan) -> SimulationRunResult:
        """Run simulation for a plan."""

        runtime_state = deepcopy(state)
        scheduled_events = (
            runtime_state.events if self.config.enable_event_injection else []
        )
        effective_end_time = derive_simulation_end_time(
            plan,
            self.config.end_time,
            self.config.start_time,
            events=scheduled_events,
            ignore_future_events=self.config.ignore_future_events,
        )
        clock = SimulationClock(self.config.start_time, effective_end_time)
        builder = RuntimeStateBuilder()
        runtime_store = RuntimeStateStore(
            builder.build_robot_states(runtime_state, plan),
            builder.build_task_states(plan, runtime_state),
            active_plan=plan,
            warehouse_state=runtime_state,
        )
        injector = EventInjector(runtime_state.events if self.config.enable_event_injection else [])
        handler = EventHandler()
        engine = ExecutionEngine(
            self.config.battery_consumption_per_step,
            self.config.idle_battery_consumption_per_step,
            self.config.terminal_dwell_steps,
        )
        replan_service = ReplanService(
            config=ReplanConfig(
                policy=self.config.replan_policy,
                max_scope_expansions=self.config.max_scope_expansions,
                enable_global_fallback=self.config.enable_global_fallback,
                terminal_dwell_steps=self.config.terminal_dwell_steps,
                movement_energy_rate_per_edge=(
                    self.config.battery_consumption_per_step
                ),
                idle_energy_rate_per_step=(
                    self.config.idle_battery_consumption_per_step
                ),
            )
        )
        current_plan = plan
        frames = []
        injected = []
        triggers = []
        replans = []
        event_exposures = {
            event.event_id: {
                "event_id": event.event_id,
                "event_type": str(event.event_type),
                "scheduled": True,
                "scheduled_time": int(event.trigger_time),
                "injected": False,
                "applied": False,
                "effective": False,
                "affected_robot_ids": [],
                "affected_task_ids": [],
                "replan_triggered": False,
                "replan_attempted": False,
                "replan_applied": False,
            }
            for event in scheduled_events
        }
        replan_time_seconds = 0.0
        early_stop_reason = "horizon_reached"
        while not clock.is_finished():
            time_step = clock.tick()
            notes = engine.step(time_step, current_plan, runtime_store)
            active_events = injector.get_events_at(time_step)
            for event in active_events:
                exposure = event_exposures[event.event_id]
                exposure["injected"] = True
                exposure["injected_time"] = time_step
                urgent_task_id: str | None = None
                if event.event_type == EventType.URGENT_ORDER_INSERTED:
                    urgent_task_id = self._add_urgent_runtime_task(
                        runtime_state,
                        runtime_store,
                        event,
                        time_step,
                    )
                result = handler.handle_event(event, runtime_store, current_plan)
                if event.event_type == EventType.URGENT_ORDER_INSERTED:
                    if urgent_task_id is None:
                        result.applied = False
                        result.affected_task_ids = []
                        result.metadata["state_changed"] = False
                        result.metadata["failure_reason"] = "urgent_task_materialization_failed"
                    else:
                        result.affected_task_ids = [urgent_task_id]
                        result.metadata["state_changed"] = True
                        result.metadata["runtime_task_id"] = urgent_task_id
                        urgent_task = runtime_store.get_task(urgent_task_id)
                        if urgent_task is not None:
                            result.metadata["event_subtype"] = (
                                urgent_task.metadata.get("event_subtype")
                            )
                            result.metadata["task_semantics"] = (
                                urgent_task.metadata.get("workflow_semantics")
                            )
                            result.metadata["destination_resource_type"] = (
                                urgent_task.metadata.get(
                                    "destination_resource_type"
                                )
                            )
                injected.append(result)
                exposure["applied"] = bool(result.applied)
                execution_effective = bool(
                    result.applied
                    and (
                        result.metadata.get("state_changed")
                        or result.affected_robot_ids
                        or result.affected_task_ids
                    )
                )
                if event.event_type == EventType.AISLE_BLOCKED:
                    # Persisting a closure is an applied environment mutation,
                    # but it is only an effective experimental disturbance when
                    # the active/future execution plan actually crosses it.
                    execution_effective = bool(
                        result.applied and result.metadata.get("paths_affected")
                    )
                exposure["effective"] = execution_effective
                exposure["affected_robot_ids"] = list(result.affected_robot_ids)
                exposure["affected_task_ids"] = list(result.affected_task_ids)
                exposure["injection_metadata"] = dict(result.metadata)
                trigger = handler.should_trigger_replan(event, result)
                if trigger:
                    # ``engine.step(time_step)`` has already consumed the
                    # current tick.  A replacement plan can first execute on
                    # the next tick; retain the event time separately.
                    trigger.metadata = dict(trigger.metadata)
                    trigger.metadata["event_time_step"] = int(time_step)
                    trigger.metadata["execution_start_time"] = int(
                        time_step + 1
                    )
                    exposure["replan_triggered"] = True
                    exposure["replan_trigger_id"] = trigger.trigger_id
                    triggers.append(trigger)
                    if self.config.enable_replanning and len(replans) < self.config.max_replans:
                        exposure["replan_attempted"] = True
                        remaining = [task for task in runtime_store.tasks.values() if task.status != TaskStatus.COMPLETED]
                        replan_started = time.perf_counter()
                        replan_result = replan_service.replan(trigger, runtime_state, current_plan, runtime_store, remaining)
                        duration = time.perf_counter() - replan_started
                        replan_time_seconds += duration
                        replan_result.metadata["duration_seconds"] = round(duration, 4)
                        active_fingerprints = plan_fingerprint_layers(
                            current_plan
                        )
                        proposed_fingerprints = (
                            plan_fingerprint_layers(replan_result.new_plan)
                            if replan_result.new_plan is not None
                            else {
                                "schedule_fingerprint": None,
                                "path_fingerprint": None,
                                "execution_fingerprint": None,
                            }
                        )
                        prior_metadata = dict(replan_result.metadata)
                        replan_result.metadata.update(
                            {
                                "old_schedule_fingerprint": active_fingerprints[
                                    "schedule_fingerprint"
                                ],
                                "new_schedule_fingerprint": (
                                    proposed_fingerprints[
                                        "schedule_fingerprint"
                                    ]
                                    or prior_metadata.get(
                                        "new_schedule_fingerprint"
                                    )
                                ),
                                "old_path_fingerprint": active_fingerprints[
                                    "path_fingerprint"
                                ],
                                "new_path_fingerprint": (
                                    proposed_fingerprints["path_fingerprint"]
                                    or prior_metadata.get(
                                        "new_path_fingerprint"
                                    )
                                ),
                                "old_execution_fingerprint": active_fingerprints[
                                    "execution_fingerprint"
                                ],
                                "new_execution_fingerprint": (
                                    proposed_fingerprints[
                                        "execution_fingerprint"
                                    ]
                                    or prior_metadata.get(
                                        "new_execution_fingerprint"
                                    )
                                ),
                            }
                        )
                        fingerprint_comparison = (
                            compare_execution_fingerprints(
                                current_plan,
                                replan_result.new_plan,
                            )
                            if replan_result.new_plan is not None
                            else str(
                                prior_metadata.get(
                                    "fingerprint_comparison",
                                    "unverifiable",
                                )
                            )
                        )
                        if fingerprint_comparison not in {
                            "equal",
                            "changed",
                            "unverifiable",
                        }:
                            fingerprint_comparison = "unverifiable"
                        replan_result.metadata["fingerprint_comparison"] = (
                            fingerprint_comparison
                        )
                        replan_result.metadata["fingerprint_verifiable"] = (
                            fingerprint_comparison != "unverifiable"
                        )
                        replan_result.metadata["execution_changed"] = (
                            fingerprint_comparison == "changed"
                        )
                        if (
                            replan_result.success
                            and fingerprint_comparison == "equal"
                        ):
                            proposed_plan_id = (
                                replan_result.metadata.get("proposed_plan_id")
                                or (
                                    replan_result.new_plan_id
                                    if replan_result.new_plan_id
                                    != current_plan.plan_id
                                    else None
                                )
                            )
                            replan_result.skipped = True
                            replan_result.skipped_reason = "no_replan_required"
                            replan_result.new_plan_id = current_plan.plan_id
                            replan_result.explanation = (
                                "The proposed plan was execution-equivalent to "
                                "the active plan; runtime application was skipped."
                            )
                            replan_result.metadata.update(
                                {
                                    "benign_skip": True,
                                    "same_plan_id": True,
                                    "replan_outcome": "no_replan_required",
                                }
                            )
                            if proposed_plan_id is not None:
                                replan_result.metadata["proposed_plan_id"] = (
                                    proposed_plan_id
                                )
                            replan_result.new_plan = None
                        elif (
                            replan_result.success
                            and fingerprint_comparison == "unverifiable"
                        ):
                            proposed_plan_id = (
                                replan_result.metadata.get("proposed_plan_id")
                                or replan_result.new_plan_id
                            )
                            replan_result.success = False
                            replan_result.new_plan_id = None
                            replan_result.explanation = (
                                "The proposed plan lacked a verifiable "
                                "execution fingerprint; runtime application "
                                "was rejected (fail-closed)."
                            )
                            replan_result.metadata.update(
                                {
                                    "same_plan_id": True,
                                    "replan_outcome": (
                                        "fingerprint_unverifiable"
                                    ),
                                }
                            )
                            if proposed_plan_id is not None:
                                replan_result.metadata["proposed_plan_id"] = (
                                    proposed_plan_id
                                )
                            replan_result.new_plan = None
                        applied = bool(
                            replan_result.success
                            and replan_result.new_plan is not None
                            and not replan_result.skipped
                            and fingerprint_comparison == "changed"
                        )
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
                                affected_robot_ids=set(
                                    replan_result.metadata.get(
                                        "affected_egress_robot_ids",
                                        [],
                                    )
                                ),
                            )
                        replan_result.metadata["execution_plan_applied"] = applied
                        replan_result.metadata["time_step"] = time_step
                        replan_result.metadata["execution_start_time"] = int(
                            trigger.metadata["execution_start_time"]
                        )
                        replans.append(replan_result)
                        exposure["replan_result_id"] = replan_result.replan_id
                        exposure["replan_success"] = bool(replan_result.success)
                        exposure["replan_applied"] = applied
                        exposure["replan_skipped"] = bool(
                            replan_result.skipped
                        )
                        exposure["replan_skipped_reason"] = (
                            replan_result.skipped_reason
                        )
                        exposure["replan_benign_skip"] = bool(
                            replan_result.metadata.get("benign_skip")
                        )
                        if applied:
                            for task_id in replan_result.affected_tasks:
                                task = runtime_store.get_task(task_id)
                                if task is not None:
                                    task.replanned = True
                    elif not self.config.enable_replanning:
                        skipped_result = ReplanResult(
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
                        replans.append(skipped_result)
                        exposure["replan_result_id"] = skipped_result.replan_id
                        exposure["replan_skipped_reason"] = skipped_result.skipped_reason
                    else:
                        skipped_result = ReplanResult(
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
                        replans.append(skipped_result)
                        exposure["replan_result_id"] = skipped_result.replan_id
                        exposure["replan_skipped_reason"] = skipped_result.skipped_reason
            frames.append(runtime_store.snapshot(time_step, active_events=active_events, notes=notes, plan_id=current_plan.plan_id))
            if (
                runtime_store.tasks
                and all(task.status == TaskStatus.COMPLETED for task in runtime_store.tasks.values())
                and not _post_service_motion_pending(current_plan, time_step)
                and (
                    self.config.ignore_future_events
                    or not injector.has_pending_events()
                )
            ):
                early_stop_reason = "all_tasks_completed"
                break
        metrics = SimulationMetricsCalculator().calculate(frames, plan, replans)
        execution_energy_model = {
            "model_id": "hmars.simulation_energy.runtime_edge_meter.v1",
            "scope": "simulation_execution",
            "semantics": "stepwise_observed_motion_and_physical_charging",
            "is_planning_estimator": False,
            "parameters": {
                "movement_energy_rate_per_edge": float(
                    self.config.battery_consumption_per_step
                ),
                "idle_energy_rate_per_step": float(
                    self.config.idle_battery_consumption_per_step
                ),
            },
            "components": {
                "movement": "observed_grid_edges",
                "idle": "non_moving_non_charging_execution_ticks",
                "charging": "registered_physical_charger_rate",
                "payload": "not_modeled_in_execution_meter",
                "turn": "not_modeled_in_execution_meter",
                "congestion": "reported_separately_not_energy_charged",
            },
            "units": {
                "battery": "percentage_points",
                "movement": "grid_edges",
                "idle": "simulation_time_steps",
            },
        }
        metrics["execution_energy_model"] = execution_energy_model
        metrics.setdefault("energy_metrics", {})[
            "execution_energy_model"
        ] = execution_energy_model
        metrics.update(
            {
                "effective_end_time": effective_end_time,
                "requested_end_time": self.config.end_time,
                "early_stop_reason": early_stop_reason,
                "replan_time_seconds": round(replan_time_seconds, 4),
                "replan_policy": self.config.replan_policy,
                "movement_energy_rate_per_edge": self.config.battery_consumption_per_step,
                "idle_energy_rate_per_step": self.config.idle_battery_consumption_per_step,
                "future_events_ignored": self.config.ignore_future_events,
                "scheduled_event_count": len(event_exposures),
                "injected_event_count": sum(
                    bool(item["injected"]) for item in event_exposures.values()
                ),
                "effective_event_count": sum(
                    bool(item["effective"]) for item in event_exposures.values()
                ),
                "event_exposures": list(event_exposures.values()),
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
                "runtime_narrow_aisle_capacity_events": conflict_payload[
                    "runtime_narrow_aisle_capacity_events"
                ],
                "narrow_aisle_capacity_samples": conflict_payload[
                    "narrow_aisle_capacity_samples"
                ],
                "shared_resource_waits": conflict_payload["shared_resource_waits"],
                "congestion_exposure_samples": conflict_payload["congestion_exposure_samples"],
                "proximity_warnings": conflict_payload["proximity_warnings"],
                "robot_time_samples": conflict_payload["robot_time_samples"],
                "active_robot_time_samples": conflict_payload["active_robot_time_samples"],
                "congestion_exposure_per_robot_time": conflict_payload[
                    "congestion_exposure_per_robot_time"
                ],
                "shared_resource_wait_per_robot_time": conflict_payload[
                    "shared_resource_wait_per_robot_time"
                ],
                "proximity_warning_per_robot_time": conflict_payload[
                    "proximity_warning_per_robot_time"
                ],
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
            event_exposures=list(event_exposures.values()),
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
            sum(
                not (
                    item.skipped
                    and item.skipped_reason == "no_replan_required"
                    and isinstance(item.metadata, dict)
                    and item.metadata.get("benign_skip") is True
                )
                for item in replans
            ),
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
    ) -> str | None:
        """Materialize an urgent-order event as an executable runtime task."""

        order_id = str(event.target_id or f"urgent_order_{event.event_id}")
        task_id = f"task_{order_id}"
        if runtime_store.get_task(task_id) is not None:
            return None
        item_id = str(event.payload.get("item_id", ""))
        item = next((candidate for candidate in state.items if candidate.item_id == item_id), None)
        shelf = next((candidate for candidate in state.shelves if item_id in candidate.item_ids), None)
        if shelf is None:
            return None
        event_subtype = str(
            event.payload.get("event_subtype")
            or "workstation_handoff"
        ).strip()
        if event_subtype == "workstation_handoff":
            destination = SimulationService._registered_event_destination(
                event.payload.get("workstation_location"),
                state.warehouse_map.workstations,
                allow_default=True,
            )
            workflow_semantics = (
                "AMR execution ends at the workstation; fixed automation owns "
                "final delivery handoff."
            )
            destination_resource_type = "workstation"
            process_flow = [
                "storage_shelf_pickup",
                "amr_transport",
                "workstation_processing",
                "automated_delivery_handoff",
            ]
        elif event_subtype == "direct_delivery":
            destination = SimulationService._registered_event_destination(
                event.payload.get("delivery_location"),
                state.warehouse_map.delivery_points,
                allow_default=False,
            )
            workflow_semantics = (
                "Explicit runtime direct-delivery event; AMR transports the "
                "item from the shelf to a registered delivery point."
            )
            destination_resource_type = "delivery_point"
            process_flow = [
                "storage_shelf_pickup",
                "amr_direct_delivery",
                "delivery_handoff",
            ]
        else:
            return None
        if destination is None:
            return None
        registered_pickup = event.payload.get("pickup_location")
        if isinstance(registered_pickup, dict):
            try:
                pickup = Position(**registered_pickup)
            except Exception:
                return None
            if pickup != shelf.position:
                return None
        order = Order(
            order_id=order_id,
            item_id=item_id,
            shelf_id=shelf.shelf_id,
            pickup_location=deepcopy(shelf.position),
            delivery_location=deepcopy(destination),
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
                metadata={
                    "event_id": event.event_id,
                    "urgent": True,
                    "deadline": order.deadline,
                    "event_subtype": event_subtype,
                    "destination_resource_type": destination_resource_type,
                    "process_flow": process_flow,
                    "workflow_semantics": workflow_semantics,
                },
                release_time=time_step,
            )
        )
        return task_id

    @staticmethod
    def _registered_event_destination(
        raw_destination,
        registered_destinations: list[Position],
        *,
        allow_default: bool,
    ) -> Position | None:
        """Resolve an event destination only from its declared facility class."""

        if isinstance(raw_destination, dict):
            try:
                destination = Position(**raw_destination)
            except Exception:
                return None
            if destination in registered_destinations:
                return destination
            return None
        if allow_default and registered_destinations:
            return deepcopy(registered_destinations[0])
        return None


def _post_service_motion_pending(plan: SchedulePlan, current_time: int) -> bool:
    """Return whether typed post-task execution is still scheduled.

    Task completion alone cannot terminate simulation while a charging window
    or terminal egress remains active/future.  Both produce execution-quality
    evidence and must reach their declared end before outcomes become final.
    """

    for schedule in plan.robot_schedules:
        if any(
            int(current_time) < int(action.planned_end_time)
            for action in schedule.charging_actions
        ):
            return True
        egress = schedule.terminal_egress
        if egress is not None and int(current_time) < int(
            egress.planned_end_time
        ):
            return True
    return False


def derive_simulation_end_time(
    plan: SchedulePlan,
    requested_end_time: int | None = None,
    start_time: int = 0,
    *,
    events: list | None = None,
    ignore_future_events: bool = False,
) -> int:
    """Cover plan completion, charging intervals, and registered events."""

    values = [int(start_time)]
    values.extend(int(item.planned_end_time) for item in plan.task_records if item.planned_end_time is not None)
    values.extend(int(item.planned_end_time) for item in plan.robot_schedules if item.planned_end_time is not None)
    for assignment in plan.assignments:
        if assignment.planned_end_time is not None:
            values.append(int(assignment.planned_end_time))
        if assignment.path and assignment.path.path:
            values.append(max(int(step.t) for step in assignment.path.path))
    for schedule in plan.robot_schedules:
        for action in schedule.charging_actions:
            values.append(int(action.planned_end_time))
        if schedule.terminal_egress is not None:
            values.append(int(schedule.terminal_egress.planned_end_time))
    if not ignore_future_events:
        values.extend(
            int(event.trigger_time)
            for event in (events or [])
        )
    for key in ("estimated_completion_time", "global_makespan", "makespan"):
        value = plan.metrics.get(key)
        if isinstance(value, int | float):
            values.append(int(value))
    planned_horizon = max(values)
    return max(planned_horizon, int(requested_end_time)) if requested_end_time is not None else planned_horizon
