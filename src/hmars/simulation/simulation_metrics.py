"""Simulation metric calculation."""

from __future__ import annotations

from statistics import mean
from typing import Any

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import ReplanResult, SchedulePlan
from hmars.core.run_evidence import plan_version_for
from hmars.simulation.charging_identity import charging_action_id
from hmars.simulation.schemas import RuntimeRobotState, RuntimeTaskState, SimulationFrame


class SimulationMetricsCalculator:
    """Calculate execution metrics from frames and replans."""

    def __init__(
        self,
        *,
        battery_warning_threshold: float = 30.0,
        battery_critical_threshold: float = 10.0,
    ):
        """Create a calculator with explicit execution-energy thresholds."""

        self.battery_warning_threshold = float(battery_warning_threshold)
        self.battery_critical_threshold = float(battery_critical_threshold)

    def calculate(
        self,
        frames: list[SimulationFrame],
        initial_plan: SchedulePlan,
        replan_results: list[ReplanResult],
    ) -> dict[str, Any]:
        """Return simulation metrics."""

        last = frames[-1] if frames else None
        task_states = last.task_states if last else []
        robot_states = last.robot_states if last else []
        completed = [task for task in task_states if task.status == TaskStatus.COMPLETED]
        failed = [task for task in task_states if task.status == TaskStatus.FAILED]
        batteries = [float(robot.battery) for robot in robot_states]
        all_robot_states = [robot for frame in frames for robot in frame.robot_states]
        all_batteries = [float(robot.battery) for robot in all_robot_states]
        total_distance = sum(int(robot.completed_path_steps) for robot in robot_states)
        total_wait_steps = sum(int(robot.completed_wait_steps) for robot in robot_states)
        movement_energy = sum(float(robot.movement_energy_consumed) for robot in robot_states)
        idle_energy = sum(float(robot.idle_energy_consumed) for robot in robot_states)
        charging_energy = sum(float(robot.charging_energy_received) for robot in robot_states)
        minimum_battery = min(all_batteries) if all_batteries else 0.0
        task_metrics = self._task_metrics(task_states, initial_plan)
        deadline_metrics = self._deadline_metrics(task_states, last.time_step if last else 0)
        energy_metrics = self._energy_metrics(frames, initial_plan, replan_results)
        applied_replan_count = sum(
            1 for result in replan_results if _is_applied_replan(result)
        )
        benign_skipped_replan_count = sum(
            1 for result in replan_results if _is_benign_skipped_replan(result)
        )
        observed_egress_versions = {
            schedule.terminal_egress.egress_id
            for candidate_plan in [
                initial_plan,
                *(
                    result.new_plan
                    for result in replan_results
                    if result.new_plan is not None
                    and _is_applied_replan(result)
                ),
            ]
            for schedule in candidate_plan.robot_schedules
            if schedule.terminal_egress is not None
        }
        observed_egress_lifecycles = {
            (
                schedule.terminal_egress.robot_id,
                schedule.terminal_egress.after_task_id,
            )
            for candidate_plan in [
                initial_plan,
                *(
                    result.new_plan
                    for result in replan_results
                    if result.new_plan is not None
                    and _is_applied_replan(result)
                ),
            ]
            for schedule in candidate_plan.robot_schedules
            if schedule.terminal_egress is not None
        }
        planned_terminal_egress_count = len(observed_egress_lifecycles)
        completed_terminal_egress_count = sum(
            robot.metadata.get("terminal_egress_status") == "completed"
            for robot in robot_states
        )
        failed_terminal_egress_count = sum(
            robot.metadata.get("terminal_egress_status") == "failed"
            for robot in robot_states
        )
        terminal_egress_movement_edges = sum(
            int(robot.metadata.get("terminal_egress_movement_edges", 0) or 0)
            for robot in robot_states
        )
        metrics: dict[str, Any] = {
            "total_time_steps": len(frames),
            "completed_task_count": len(completed),
            "failed_task_count": len(failed),
            "completion_rate": task_metrics["completion_rate"],
            "average_task_finish_time": round(mean([task.finish_time for task in completed if task.finish_time is not None]), 4) if completed else 0.0,
            "total_replan_count": len(replan_results),
            "successful_replan_count": applied_replan_count,
            "benign_skipped_replan_count": benign_skipped_replan_count,
            "failed_replan_count": max(
                0,
                len(replan_results)
                - applied_replan_count
                - benign_skipped_replan_count,
            ),
            "robot_fault_count": sum(1 for robot in robot_states if robot.status == RobotStatus.FAULT),
            "battery_failure_count": energy_metrics["energy_failure_count"],
            "event_count": sum(len(frame.active_events) for frame in frames),
            "average_robot_battery": round(mean(batteries), 4) if batteries else 0.0,
            "min_robot_battery": minimum_battery,
            "min_battery": minimum_battery,
            "minimum_battery": minimum_battery,
            "max_robot_battery": max(batteries) if batteries else 0.0,
            "total_distance_executed": total_distance,
            "total_execution_distance": total_distance,
            "completed_movement_edges": total_distance,
            "completed_wait_steps": total_wait_steps,
            "movement_energy_consumed": round(movement_energy, 6),
            "idle_energy_consumed": round(idle_energy, 6),
            "charging_energy_received": round(charging_energy, 6),
            "idle_robot_count": sum(1 for robot in robot_states if robot.status == RobotStatus.IDLE),
            "active_robot_count": sum(1 for robot in robot_states if robot.status == RobotStatus.BUSY),
            "planned_terminal_egress_count": planned_terminal_egress_count,
            "terminal_egress_plan_version_count": len(
                observed_egress_versions
            ),
            "completed_terminal_egress_count": completed_terminal_egress_count,
            "failed_terminal_egress_count": failed_terminal_egress_count,
            "terminal_egress_completion_rate": round(
                completed_terminal_egress_count
                / max(planned_terminal_egress_count, 1),
                4,
            ),
            "terminal_egress_movement_edges": terminal_egress_movement_edges,
            "parked_robot_count": sum(
                robot.task_phase == "parked" for robot in robot_states
            ),
            "legacy_hold_in_place_robot_count": sum(
                robot.task_phase == "legacy_hold_in_place"
                for robot in robot_states
            ),
            "terminal_egress_replan_count": sum(
                bool(result.metadata.get("terminal_egress_replan"))
                and _is_applied_replan(result)
                for result in replan_results
            ),
            "deadline_delay": deadline_metrics["total_lateness"],
            "execution_on_time_rate": deadline_metrics[
                "execution_on_time_rate"
            ],
            "deadline_utility": deadline_metrics["deadline_utility"],
            "execution_deadline_utility": deadline_metrics[
                "deadline_utility"
            ],
            "average_lateness_all_tasks": deadline_metrics[
                "average_lateness_all_tasks"
            ],
            "average_lateness_late_tasks": deadline_metrics[
                "average_lateness_late_tasks"
            ],
            "robots_below_warning_threshold": energy_metrics["robots_below_warning_threshold"],
            "robots_below_critical_threshold": energy_metrics["robots_below_critical_threshold"],
            "energy_failure_count": energy_metrics["energy_failure_count"],
            "charging_action_count": energy_metrics["charging_action_count"],
            "planned_charging_request_count": energy_metrics[
                "effective_charging_request_count"
            ],
            "executed_charging_request_count": energy_metrics[
                "executed_charging_action_count"
            ],
            "cancelled_charging_request_count": energy_metrics[
                "cancelled_charging_request_count"
            ],
            "unserved_charging_request_count": energy_metrics["unserved_charging_request_count"],
            "charging_request_conservation_ok": energy_metrics[
                "charging_request_conservation_ok"
            ],
            "task_metrics": task_metrics,
            "deadline_metrics": deadline_metrics,
            "energy_metrics": energy_metrics,
        }
        return metrics

    @staticmethod
    def _task_metrics(
        task_states: list[RuntimeTaskState],
        initial_plan: SchedulePlan,
    ) -> dict[str, Any]:
        planned_ids = {
            record.task_id
            for record in initial_plan.task_records
        } | {
            assignment.task_id
            for assignment in initial_plan.assignments
        }
        assigned_plan_ids = {assignment.task_id for assignment in initial_plan.assignments}
        simulated_ids = {task.task_id for task in task_states}
        completed_ids = {
            task.task_id
            for task in task_states
            if task.status == TaskStatus.COMPLETED
        }
        failed_ids = {
            task.task_id
            for task in task_states
            if task.status == TaskStatus.FAILED
        }
        runtime_unassigned_ids = {
            task.task_id
            for task in task_states
            if not task.assigned_robot_id
        }
        unassigned_ids = (planned_ids - assigned_plan_ids) | runtime_unassigned_ids
        inserted_ids = simulated_ids - planned_ids
        evaluation_ids = planned_ids | simulated_ids
        return {
            "planned_tasks": len(planned_ids),
            "simulated_tasks": len(simulated_ids),
            "completed_tasks": len(completed_ids),
            "failed_tasks": len(failed_ids),
            "unassigned_tasks": len(unassigned_ids),
            "inserted_runtime_tasks": len(inserted_ids),
            "completion_rate": round(
                len(completed_ids & evaluation_ids) / max(len(evaluation_ids), 1),
                4,
            ),
        }

    @staticmethod
    def _deadline_metrics(
        task_states: list[RuntimeTaskState],
        current_time: int,
    ) -> dict[str, Any]:
        lateness_values = []
        deadline_utility_sum = 0.0
        deadline_evaluated = 0
        on_time = 0
        completed = 0
        for task in task_states:
            is_completed = task.status == TaskStatus.COMPLETED
            if is_completed:
                completed += 1
            deadline = _as_int(task.metadata.get("deadline")) if isinstance(task.metadata, dict) else None
            release_time = _as_int(task.release_time)
            if isinstance(task.metadata, dict):
                release_time = _as_int(
                    task.metadata.get(
                        "release_time",
                        task.metadata.get("created_time", release_time),
                    )
                )
            if deadline is None:
                lateness = max(0, int(task.delay or 0))
            elif is_completed and task.finish_time is not None:
                lateness = max(0, int(task.finish_time) - deadline, int(task.delay or 0))
            elif current_time > deadline:
                lateness = current_time - deadline
            else:
                lateness = 0
            lateness_values.append(lateness)
            if is_completed and lateness == 0:
                on_time += 1
            if deadline is not None:
                deadline_evaluated += 1
                if is_completed and task.finish_time is not None:
                    available_window = max(
                        int(deadline) - int(release_time or 0),
                        1,
                    )
                    deadline_utility_sum += max(
                        0.0,
                        1.0 - float(lateness) / available_window,
                    )
        late_values = [value for value in lateness_values if value > 0]
        total_lateness = sum(late_values)
        total = len(task_states)
        average_all_tasks = round(total_lateness / max(total, 1), 4)
        average_late_tasks = round(total_lateness / max(len(late_values), 1), 4)
        execution_on_time_rate = round(on_time / max(total, 1), 4)
        deadline_utility = round(deadline_utility_sum / max(total, 1), 4)
        return {
            "total_task_count": total,
            "completed_task_count": completed,
            "on_time_task_count": on_time,
            "late_task_count": len(late_values),
            "total_lateness": total_lateness,
            # Backwards-compatible field.  Explicit fields below remove the
            # historical ambiguity between all-task and late-task means.
            "average_lateness": average_late_tasks,
            "average_lateness_all_tasks": average_all_tasks,
            "average_lateness_late_tasks": average_late_tasks,
            "max_lateness": max(late_values, default=0),
            "deadline_evaluated_task_count": deadline_evaluated,
            "on_time_rate": execution_on_time_rate,
            "execution_on_time_rate": execution_on_time_rate,
            "deadline_utility": deadline_utility,
            # Historical field retained as the binary on-time rate.  New code
            # must use ``execution_on_time_rate`` or ``deadline_utility``.
            "deadline_satisfaction_normalized": execution_on_time_rate,
        }

    def _energy_metrics(
        self,
        frames: list[SimulationFrame],
        initial_plan: SchedulePlan,
        replan_results: list[ReplanResult],
    ) -> dict[str, Any]:
        all_states = [robot for frame in frames for robot in frame.robot_states]
        minimum_battery = min((float(robot.battery) for robot in all_states), default=0.0)
        warning_robots = {
            robot.robot_id
            for robot in all_states
            if float(robot.battery) < self.battery_warning_threshold
        }
        critical_robots = {
            robot.robot_id
            for robot in all_states
            if float(robot.battery) < self.battery_critical_threshold
        }
        failed_robots = {
            robot.robot_id
            for robot in all_states
            if str(robot.fault_reason or "").startswith("battery_depleted")
            or (
                isinstance(robot.metadata, dict)
                and robot.metadata.get("initial_battery_state_invalid") is True
            )
        }
        charging_actions = max(
            _count_charging_episodes(frames),
            sum(
                int(robot.charging_episode_count)
                for robot in (frames[-1].robot_states if frames else [])
            ),
        )
        lifecycle = _charging_request_lifecycle(
            frames,
            initial_plan,
            replan_results,
        )
        outcomes = lifecycle["known_outcomes"]
        executed_action_count = int(lifecycle["executed_request_count"])
        charging_energy_shortfalls = [
            outcome
            for outcome in outcomes.values()
            if isinstance(outcome, dict)
            and outcome.get("status") == "executed_with_energy_shortfall"
        ]
        planned_charging_actions = int(lifecycle["effective_request_count"])
        unserved_charging = int(lifecycle["unserved_request_count"])
        return {
            "minimum_battery": minimum_battery,
            "robots_below_warning_threshold": len(warning_robots),
            "robots_below_critical_threshold": len(critical_robots),
            "energy_failure_count": len(failed_robots),
            "charging_action_count": charging_actions,
            # Backwards-compatible action fields now use the complete adopted
            # runtime lifecycle rather than only the initial plan.  This keeps
            # replan-inserted actions in the denominator and prevents a
            # replaced future action from being reported as unserved.
            "planned_charging_action_count": planned_charging_actions,
            "executed_charging_action_count": executed_action_count,
            "charging_energy_shortfall_count": len(charging_energy_shortfalls),
            "charging_energy_shortfall_total": round(
                sum(
                    max(0.0, float(outcome.get("completion_delta", 0.0)))
                    for outcome in charging_energy_shortfalls
                ),
                6,
            ),
            "unserved_charging_request_count": unserved_charging,
            "charging_request_lifecycle_version": "1.0",
            "initial_planned_charging_request_count": lifecycle[
                "initial_request_count"
            ],
            "adopted_replan_charging_request_count": lifecycle[
                "adopted_replan_request_count"
            ],
            "effective_charging_request_count": planned_charging_actions,
            "cancelled_charging_request_count": lifecycle[
                "cancelled_request_count"
            ],
            "failed_charging_replan_count": lifecycle[
                "failed_charging_replan_count"
            ],
            "failed_explicit_charging_request_count": lifecycle[
                "failed_explicit_request_count"
            ],
            "orphan_charging_outcome_count": lifecycle[
                "orphan_outcome_count"
            ],
            "duplicate_charging_action_declaration_count": lifecycle[
                "duplicate_plan_declaration_count"
            ],
            "charging_request_conservation_ok": lifecycle[
                "conservation_ok"
            ],
            "charging_request_conservation_delta": lifecycle[
                "conservation_delta"
            ],
            "charging_request_lifecycle": lifecycle["records"],
            "warning_threshold": self.battery_warning_threshold,
            "critical_threshold": self.battery_critical_threshold,
        }


def _count_charging_episodes(frames: list[SimulationFrame]) -> int:
    previous_status: dict[str, str] = {}
    episodes = 0
    for frame in sorted(frames, key=lambda item: item.time_step):
        for robot in frame.robot_states:
            status = _status(robot)
            if status == "charging" and previous_status.get(robot.robot_id) != "charging":
                episodes += 1
            previous_status[robot.robot_id] = status
    return episodes


def _charging_request_lifecycle(
    frames: list[SimulationFrame],
    initial_plan: SchedulePlan,
    replan_results: list[ReplanResult],
) -> dict[str, Any]:
    """Reconcile charging requests across actually adopted plan versions.

    The execution engine intentionally identifies a physical charging action
    independently of ``plan_id``.  Metrics must use the same identity: an
    unchanged action retained by a runtime plan is one request, a newly added
    action is adopted into the denominator, and a future action removed by an
    applied replacement is cancelled rather than falsely reported unserved.
    """

    observations = _collect_charging_outcomes(frames)
    start_time = min((int(frame.time_step) for frame in frames), default=0)
    timeline: list[tuple[SchedulePlan, int, str, str | None]] = [
        (
            initial_plan,
            start_time,
            "initial_plan",
            None,
        )
    ]
    previous_time = start_time
    for result in replan_results:
        if not _is_applied_replan(result) or result.new_plan is None:
            continue
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        applied_time = _as_int(metadata.get("time_step"))
        if applied_time is None:
            applied_time = previous_time
        previous_time = max(previous_time, applied_time)
        timeline.append(
            (
                result.new_plan,
                applied_time,
                "applied_replan",
                result.replan_id,
            )
        )

    records: dict[str, dict[str, Any]] = {}
    previous_action_ids: set[str] = set()
    initial_action_ids: set[str] = set()
    final_action_ids: set[str] = set()
    duplicate_declarations = 0
    for version_index, (plan, applied_time, source, replan_id) in enumerate(
        timeline
    ):
        plan_actions, duplicate_count = _plan_charging_actions(plan)
        duplicate_declarations += duplicate_count
        action_ids = set(plan_actions)
        if version_index == 0:
            initial_action_ids = set(action_ids)
        else:
            for action_id in sorted(previous_action_ids - action_ids):
                records[action_id]["removal_events"].append(
                    {
                        "time_step": int(applied_time),
                        "replacement_plan_id": plan.plan_id,
                        "replacement_plan_version": _plan_version(plan),
                        "replan_id": replan_id,
                    }
                )

        for action_id, (robot_id, action) in plan_actions.items():
            binding = {
                "plan_id": plan.plan_id,
                "plan_version": _plan_version(plan),
                "applied_time_step": int(applied_time),
                "source": source,
                "replan_id": replan_id,
            }
            if action_id not in records:
                position = action.charging_position
                records[action_id] = {
                    "action_id": action_id,
                    "request_version": _plan_version(plan),
                    "robot_id": robot_id,
                    "charger_id": action.charger_id,
                    "anchor_task_id": action.anchor_task_id,
                    "planned_start_time": int(action.planned_start_time),
                    "planned_end_time": int(action.planned_end_time),
                    "charging_position": (
                        position.model_dump(mode="json")
                        if position is not None
                        else None
                    ),
                    "introduced_plan_id": plan.plan_id,
                    "introduced_plan_version": _plan_version(plan),
                    "introduced_time_step": int(applied_time),
                    "introduced_source": source,
                    "plan_bindings": [binding],
                    "removal_events": [],
                }
            elif not any(
                item["plan_id"] == plan.plan_id
                and item["applied_time_step"] == int(applied_time)
                for item in records[action_id]["plan_bindings"]
            ):
                records[action_id]["plan_bindings"].append(binding)
        previous_action_ids = action_ids
        final_action_ids = action_ids

    known_outcomes: dict[str, dict[str, Any]] = {}
    executed = 0
    cancelled = 0
    unserved = 0
    for action_id, record in records.items():
        observation = observations.get(action_id, {})
        outcome = observation.get("terminal_outcome") or observation.get(
            "latest_outcome"
        )
        if isinstance(outcome, dict):
            known_outcomes[action_id] = outcome
        outcome_status = (
            str(outcome.get("status"))
            if isinstance(outcome, dict) and outcome.get("status") is not None
            else None
        )
        first_terminal_time = observation.get("first_terminal_time")
        target_reached_time = observation.get("target_reached_time")
        completed_by_time = _minimum_optional_int(
            first_terminal_time
            if outcome_status
            in {"executed", "executed_with_energy_shortfall"}
            else None,
            target_reached_time,
        )
        last_removal = (
            record["removal_events"][-1]
            if record["removal_events"] and action_id not in final_action_ids
            else None
        )
        legitimately_replaced = bool(
            last_removal
            and int(last_removal["time_step"])
            < int(record["planned_end_time"])
            and (
                completed_by_time is None
                or int(completed_by_time) > int(last_removal["time_step"])
            )
            and (
                first_terminal_time is None
                or int(first_terminal_time) > int(last_removal["time_step"])
            )
        )

        if legitimately_replaced:
            lifecycle_status = "cancelled"
            lifecycle_reason = "replaced_by_applied_runtime_plan"
            cancelled += 1
            record["cancelled_at_time_step"] = int(last_removal["time_step"])
            record["cancelled_by_plan_id"] = last_removal[
                "replacement_plan_id"
            ]
            record["cancelled_by_plan_version"] = last_removal[
                "replacement_plan_version"
            ]
        elif outcome_status in {
            "executed",
            "executed_with_energy_shortfall",
        } or target_reached_time is not None:
            lifecycle_status = "executed"
            lifecycle_reason = (
                outcome.get("reason") if isinstance(outcome, dict) else None
            )
            executed += 1
        else:
            lifecycle_status = "unserved"
            lifecycle_reason = (
                outcome.get("reason")
                if isinstance(outcome, dict) and outcome.get("reason")
                else "no_terminal_execution_outcome"
            )
            unserved += 1

        record.update(
            {
                "lifecycle_status": lifecycle_status,
                "lifecycle_reason": lifecycle_reason,
                "execution_outcome_status": outcome_status,
                "first_terminal_time_step": first_terminal_time,
                "target_reached_time_step": target_reached_time,
                "last_observed_time_step": observation.get(
                    "last_observed_time"
                ),
            }
        )

    effective = len(records)
    classified = executed + cancelled + unserved
    explicit_failed_request_ids: set[str] = set()
    failed_charging_replans = 0
    for result in replan_results:
        if result.success:
            continue
        request_ids = _explicit_charging_request_ids(result)
        if request_ids:
            failed_charging_replans += 1
            explicit_failed_request_ids.update(request_ids)

    return {
        "initial_request_count": len(initial_action_ids),
        "adopted_replan_request_count": sum(
            record["introduced_source"] == "applied_replan"
            for record in records.values()
        ),
        "effective_request_count": effective,
        "executed_request_count": executed,
        "cancelled_request_count": cancelled,
        "unserved_request_count": unserved,
        "failed_charging_replan_count": failed_charging_replans,
        "failed_explicit_request_count": len(explicit_failed_request_ids),
        "orphan_outcome_count": len(set(observations) - set(records)),
        "duplicate_plan_declaration_count": duplicate_declarations,
        "conservation_ok": classified == effective and executed <= effective,
        "conservation_delta": effective - classified,
        "known_outcomes": known_outcomes,
        "records": sorted(records.values(), key=lambda item: item["action_id"]),
    }


def _plan_charging_actions(
    plan: SchedulePlan,
) -> tuple[dict[str, tuple[str, Any]], int]:
    """Return unique physical actions declared by one plan version."""

    actions: dict[str, tuple[str, Any]] = {}
    declarations = 0
    for schedule in plan.robot_schedules:
        for action in schedule.charging_actions:
            declarations += 1
            action_id = charging_action_id(schedule.robot_id, action)
            actions.setdefault(action_id, (schedule.robot_id, action))
    return actions, max(0, declarations - len(actions))


def _collect_charging_outcomes(
    frames: list[SimulationFrame],
) -> dict[str, dict[str, Any]]:
    """Collect the latest and first terminal evidence for every action."""

    observations: dict[str, dict[str, Any]] = {}
    terminal_statuses = {
        "executed",
        "executed_with_energy_shortfall",
        "unserved",
    }
    for frame in sorted(frames, key=lambda item: int(item.time_step)):
        for robot in frame.robot_states:
            outcomes = (
                robot.metadata.get("charging_action_outcomes", {})
                if isinstance(robot.metadata, dict)
                else {}
            )
            if not isinstance(outcomes, dict):
                continue
            for raw_action_id, raw_outcome in outcomes.items():
                if not isinstance(raw_outcome, dict):
                    continue
                action_id = str(raw_action_id)
                outcome = dict(raw_outcome)
                observed = observations.setdefault(action_id, {})
                observed["latest_outcome"] = outcome
                observed["last_observed_time"] = int(frame.time_step)
                status = str(outcome.get("status") or "")
                if status in terminal_statuses:
                    observed.setdefault("first_terminal_time", int(frame.time_step))
                    observed["terminal_outcome"] = outcome
                target_reached_time = _as_int(outcome.get("target_reached_time"))
                if target_reached_time is not None:
                    current = observed.get("target_reached_time")
                    observed["target_reached_time"] = (
                        target_reached_time
                        if current is None
                        else min(int(current), target_reached_time)
                    )
    return observations


def _explicit_charging_request_ids(result: ReplanResult) -> set[str]:
    """Read explicit request identities without inferring them from prose."""

    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    values: list[Any] = []
    for key in (
        "charging_request_id",
        "charging_action_id",
        "charging_request_ids",
        "charging_action_ids",
    ):
        if key in metadata:
            values.append(metadata[key])
    request = metadata.get("charging_request")
    if isinstance(request, dict):
        values.extend(
            request.get(key)
            for key in ("request_id", "action_id")
            if request.get(key) is not None
        )

    identities: set[str] = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, (list, tuple, set)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(
                value.get(key)
                for key in ("request_id", "action_id")
                if value.get(key) is not None
            )
        elif value is not None and str(value).strip():
            identities.add(str(value).strip())
    return identities


def _plan_version(plan: SchedulePlan) -> str | None:
    metrics = plan.metrics if isinstance(plan.metrics, dict) else {}
    explicit = metrics.get("plan_version") or metrics.get("plan_version_hash")
    return str(explicit) if explicit is not None else plan_version_for(plan.plan_id)


def _minimum_optional_int(*values: Any) -> int | None:
    normalized = [value for value in (_as_int(item) for item in values) if value is not None]
    return min(normalized) if normalized else None


def _is_applied_replan(result: ReplanResult) -> bool:
    """Treat a replan as successful only after it changed the active plan."""

    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    return bool(
        result.success
        and not result.skipped
        and bool(result.old_plan_id)
        and bool(result.new_plan_id)
        and result.old_plan_id != result.new_plan_id
        and metadata.get("execution_plan_applied") is True
    )


def _is_benign_skipped_replan(result: ReplanResult) -> bool:
    """Return true only for an explicit, evidence-backed no-op outcome."""

    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    return bool(
        result.success
        and result.skipped
        and result.skipped_reason == "no_replan_required"
        and bool(result.old_plan_id)
        and result.old_plan_id == result.new_plan_id
        and result.new_plan is None
        and metadata.get("benign_skip") is True
        and "execution_plan_applied" in metadata
        and metadata.get("execution_plan_applied") is False
    )


def _status(robot: RuntimeRobotState) -> str:
    value = str(robot.status).lower()
    return value.rsplit(".", 1)[-1]


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
