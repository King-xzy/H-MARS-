"""Unified MRTA allocation facade for H-MARS."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.allocation_scoring import estimate_task_distance, score_robot_task_assignment
from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.ortools_allocator import ORToolsAllocator
from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import (
    BatteryPoint,
    ChargingAction,
    GlobalSchedulePlan,
    GlobalTaskRecord,
    Robot,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TaskWave,
    WarehouseMap,
)
from hmars.core.output_paths import resolve_output_path
from hmars.utils.geometry import manhattan_distance
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class TaskAllocationConfig:
    """Configuration for MRTA candidate plan generation."""

    current_time: int = 0
    strategies: list[str] = field(
        default_factory=lambda: ["nearest_greedy", "auction_based", "ortools_cp_sat", "game_balanced"]
    )
    max_tasks_per_robot: int = 1
    low_battery_threshold: float = 30.0
    global_load_penalty: float = 0.015
    local_load_penalty: float = 0.01


class TaskAllocator:
    """Generate MRTA candidate SchedulePlans for one or more TaskWaves."""

    def __init__(self, config: TaskAllocationConfig | None = None):
        """Create the allocation facade."""

        self.config = config or TaskAllocationConfig()

    def allocate_wave(
        self,
        wave: TaskWave,
        robots: list[Robot],
        warehouse_map: WarehouseMap | None = None,
    ) -> list[SchedulePlan]:
        """Generate candidate plans for one task wave."""

        plans: list[SchedulePlan] = []
        for strategy in self.config.strategies:
            if strategy == "nearest_greedy":
                plan = self._allocate_nearest_greedy(wave, robots)
            elif strategy == "auction_based":
                plan = AuctionAllocator(
                    self.config.current_time,
                    self.config.max_tasks_per_robot,
                ).allocate(wave.tasks, robots)
            elif strategy == "ortools_cp_sat":
                plan = ORToolsAllocator(
                    self.config.current_time,
                    self.config.max_tasks_per_robot,
                ).allocate(wave.tasks, robots)
            elif strategy == "game_balanced":
                plan = self._allocate_game_balanced(wave, robots)
            else:
                continue
            plan.plan_id = f"{plan.plan_id}_{wave.wave_id}"
            plan.metrics["wave_id"] = wave.wave_id
            plan.metrics["wave_type"] = wave.metadata.get("wave_type")
            plans.append(plan)
        return plans

    def allocate_waves(
        self,
        waves: list[TaskWave],
        robots: list[Robot],
        warehouse_map: WarehouseMap | None = None,
    ) -> list[SchedulePlan]:
        """Generate one repository-wide candidate per MRTA strategy.

        ``allocate_wave`` remains the backwards-compatible single-wave API. This
        method carries robot position, battery, and availability forward between
        waves so a candidate represents the complete WES task horizon.
        """

        if not waves:
            return []
        return [
            self._allocate_global_strategy(strategy, waves, robots, warehouse_map)
            for strategy in self.config.strategies
            if strategy in {"nearest_greedy", "auction_based", "ortools_cp_sat", "game_balanced"}
        ]

    def _allocate_global_strategy(
        self,
        strategy: str,
        waves: list[TaskWave],
        robots: list[Robot],
        warehouse_map: WarehouseMap | None,
    ) -> GlobalSchedulePlan:
        """Compose sequential wave allocations into one executable global plan."""

        virtual_robots = {robot.robot_id: deepcopy(robot) for robot in robots}
        robot_available_time = {robot.robot_id: self.config.current_time for robot in robots}
        robot_sequences = {robot.robot_id: [] for robot in robots}
        battery_curves = {
            robot.robot_id: [
                BatteryPoint(time_step=self.config.current_time, battery=round(robot.battery, 4))
            ]
            for robot in robots
        }
        charging_actions = {robot.robot_id: [] for robot in robots}
        task_records: list[GlobalTaskRecord] = []
        assignments: list[ScheduleAssignment] = []
        actual_strategies: dict[str, str] = {}
        battery_model = BatteryModel()
        operational_robot_count = sum(RobotStatus(robot.status) == RobotStatus.IDLE for robot in robots)
        global_task_capacity = math.ceil(
            sum(len(wave.tasks) for wave in waves) / max(operational_robot_count, 1)
        )

        # Python's sort is stable: waves created at the same time retain the
        # WES priority order (urgent -> fragile -> heavy -> normal). Sorting by
        # wave_id here used to move urgent waves behind normal waves.
        for wave in sorted(waves, key=lambda item: item.created_time):
            for robot_id, robot in virtual_robots.items():
                robot.metadata["global_task_load"] = len(robot_sequences[robot_id])
                robot.metadata["global_task_capacity"] = global_task_capacity
            self._prepare_robots_for_wave(
                virtual_robots,
                robot_available_time,
                battery_curves,
                charging_actions,
                warehouse_map,
                wave.created_time,
            )
            max_tasks = self._global_wave_capacity(wave, list(virtual_robots.values()))
            wave_plan = self._allocate_one_strategy(
                wave,
                list(virtual_robots.values()),
                strategy,
                max_tasks,
            )
            actual_strategies[wave.wave_id] = wave_plan.strategy_name
            assigned_by_task = {item.task_id: item for item in wave_plan.assignments}
            tasks_by_id = {task.task_id: task for task in wave.tasks}

            for assignment in wave_plan.assignments:
                robot = virtual_robots[assignment.robot_id]
                task = tasks_by_id[assignment.task_id]
                tentative_energy = battery_model.estimate_consumption(robot, task, assignment)
                if not tentative_energy.feasible and warehouse_map is not None and warehouse_map.charging_zones:
                    zone = min(
                        warehouse_map.charging_zones,
                        key=lambda item: manhattan_distance(robot.position, item),
                    )
                    travel_time = int(manhattan_distance(robot.position, zone))
                    charge_start = robot_available_time[robot.robot_id] + travel_time
                    battery_before = robot.battery
                    target_battery = 100.0
                    charge_end = charge_start + max(1, math.ceil(target_battery - battery_before))
                    charging_actions[robot.robot_id].append(
                        ChargingAction(
                            planned_start_time=charge_start,
                            planned_end_time=charge_end,
                            battery_before=round(battery_before, 4),
                            battery_after=target_battery,
                            charging_position=zone,
                            reason=f"Mid-wave charge required before energy-infeasible task {task.task_id}.",
                        )
                    )
                    robot.position = deepcopy(zone)
                    robot.battery = target_battery
                    robot_available_time[robot.robot_id] = charge_end
                    battery_curves[robot.robot_id].append(
                        BatteryPoint(time_step=charge_end, battery=target_battery, source="planned_charge")
                    )
                start_time = max(robot_available_time[robot.robot_id], wave.created_time)
                estimated_distance = estimate_task_distance(robot, task)
                duration = max(1, math.ceil(estimated_distance / max(robot.speed, 0.1)))
                end_time = start_time + duration
                assignment.wave_id = wave.wave_id
                assignment.planned_start_time = start_time
                assignment.planned_end_time = end_time
                assignment.status = TaskStatus.ASSIGNED

                energy = battery_model.estimate_consumption(robot, task, assignment)
                robot.position = deepcopy(task.delivery_location)
                robot.battery = max(0.0, energy.remaining_battery)
                robot.assigned_task_id = None
                robot_available_time[robot.robot_id] = end_time
                robot_sequences[robot.robot_id].append(task.task_id)
                battery_curves[robot.robot_id].append(
                    BatteryPoint(time_step=end_time, battery=round(robot.battery, 4))
                )
                assignments.append(assignment)

            for task in wave.tasks:
                assignment = assigned_by_task.get(task.task_id)
                task_records.append(
                    GlobalTaskRecord(
                        task_id=task.task_id,
                        order_id=task.order_id,
                        wave_id=wave.wave_id,
                        pickup=task.pickup_location,
                        delivery=task.delivery_location,
                        deadline=task.deadline,
                        assigned_robot=assignment.robot_id if assignment else None,
                        status=TaskStatus.ASSIGNED if assignment else TaskStatus.CREATED,
                        planned_start_time=assignment.planned_start_time if assignment else None,
                        planned_end_time=assignment.planned_end_time if assignment else None,
                    )
                )

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
        robot_schedules = [
            RobotTaskSequence(
                robot_id=robot.robot_id,
                task_sequence=robot_sequences[robot.robot_id],
                planned_start_time=(
                    min(
                        item.planned_start_time or self.config.current_time
                        for item in assignments_by_robot[robot.robot_id]
                    )
                    if assignments_by_robot.get(robot.robot_id)
                    else None
                ),
                planned_end_time=(
                    max(
                        item.planned_end_time or self.config.current_time
                        for item in assignments_by_robot[robot.robot_id]
                    )
                    if assignments_by_robot.get(robot.robot_id)
                    else None
                ),
                battery_curve=battery_curves[robot.robot_id],
                charging_actions=charging_actions[robot.robot_id],
            )
            for robot in robots
        ]
        assigned_task_ids = {assignment.task_id for assignment in assignments}
        all_task_ids = [task.task_id for wave in waves for task in wave.tasks]
        unassigned = [task_id for task_id in all_task_ids if task_id not in assigned_task_ids]
        scores = [assignment.score for assignment in assignments]
        return GlobalSchedulePlan(
            plan_id=f"global_{strategy}",
            strategy_name=strategy,
            assignments=assignments,
            total_score=round(sum(scores), 4),
            metrics={
                "plan_scope": "global",
                "wave_count": len(waves),
                "global_task_count": len(all_task_ids),
                "assigned_task_count": len(assignments),
                "unassigned_task_count": len(unassigned),
                "used_robot_count": len({assignment.robot_id for assignment in assignments}),
                "average_assignment_score": round(mean(scores), 4) if scores else 0.0,
                "estimated_completion_rate": round(len(assignments) / max(len(all_task_ids), 1), 4),
                "actual_strategy_by_wave": actual_strategies,
                "mrta_global_load_penalty": self.config.global_load_penalty,
                "mrta_local_load_penalty": self.config.local_load_penalty,
            },
            violations=[f"unassigned_task:{task_id}" for task_id in unassigned],
            explanation=(
                f"Global {strategy} candidate carries robot state across {len(waves)} waves and "
                f"covers {len(assignments)}/{len(all_task_ids)} tasks."
            ),
            wave_ids=[wave.wave_id for wave in waves],
            task_records=task_records,
            robot_schedules=robot_schedules,
        )

    def _allocate_one_strategy(
        self,
        wave: TaskWave,
        robots: list[Robot],
        strategy: str,
        max_tasks_per_robot: int,
    ) -> SchedulePlan:
        """Run exactly one existing allocator without changing its public API."""

        if strategy == "nearest_greedy":
            return self._allocate_nearest_greedy(wave, robots, max_tasks_per_robot)
        if strategy == "auction_based":
            return AuctionAllocator(
                self.config.current_time,
                max_tasks_per_robot,
            ).allocate(wave.tasks, robots)
        if strategy == "ortools_cp_sat":
            return ORToolsAllocator(
                self.config.current_time,
                max_tasks_per_robot,
            ).allocate(wave.tasks, robots)
        return self._allocate_game_balanced(wave, robots, max_tasks_per_robot)

    def _global_wave_capacity(self, wave: TaskWave, robots: list[Robot]) -> int:
        """Allow task queues while retaining a bounded, load-aware wave capacity."""

        if not wave.tasks:
            return self.config.max_tasks_per_robot
        heaviest_payload = max(task.required_payload for task in wave.tasks)
        capable = [
            robot
            for robot in robots
            if RobotStatus(robot.status) == RobotStatus.IDLE
            and robot.battery > 5
            and robot.max_payload >= heaviest_payload
        ]
        fair_capacity = math.ceil(len(wave.tasks) / max(len(capable), 1))
        return max(self.config.max_tasks_per_robot, fair_capacity)

    def _prepare_robots_for_wave(
        self,
        robots: dict[str, Robot],
        available_time: dict[str, int],
        battery_curves: dict[str, list[BatteryPoint]],
        charging_actions: dict[str, list[ChargingAction]],
        warehouse_map: WarehouseMap | None,
        wave_time: int,
    ) -> None:
        """Make scheduled charging explicit before a robot enters another wave."""

        charging_zones = warehouse_map.charging_zones if warehouse_map is not None else []
        for robot in robots.values():
            status = RobotStatus(robot.status)
            if status in {RobotStatus.FAULT, RobotStatus.OFFLINE, RobotStatus.BUSY}:
                continue
            if status != RobotStatus.CHARGING and robot.battery >= 45.0:
                continue
            zone = (
                min(charging_zones, key=lambda item: manhattan_distance(robot.position, item))
                if charging_zones
                else None
            )
            travel_time = int(manhattan_distance(robot.position, zone)) if zone is not None else 0
            start_time = max(available_time[robot.robot_id], wave_time) + travel_time
            target_battery = 90.0
            charge_duration = max(1, math.ceil(target_battery - robot.battery))
            end_time = start_time + charge_duration
            charging_actions[robot.robot_id].append(
                ChargingAction(
                    planned_start_time=start_time,
                    planned_end_time=end_time,
                    battery_before=round(robot.battery, 4),
                    battery_after=target_battery,
                    charging_position=zone,
                    reason="Pre-wave energy reserve recovery for the global task sequence.",
                )
            )
            robot.battery = target_battery
            robot.status = RobotStatus.IDLE
            if zone is not None:
                robot.position = deepcopy(zone)
            available_time[robot.robot_id] = end_time
            battery_curves[robot.robot_id].append(
                BatteryPoint(time_step=end_time, battery=target_battery, source="planned_charge")
            )

    def summarize_plans(self, plans: list[SchedulePlan]) -> dict[str, Any]:
        """Summarize candidate MRTA plans for reporting and selection."""

        scores = [plan.total_score for plan in plans]
        best_plan = max(plans, key=lambda plan: (plan.total_score, len(plan.assignments)), default=None)
        strategy_counts: dict[str, int] = {}
        for plan in plans:
            strategy_counts[plan.strategy_name] = strategy_counts.get(plan.strategy_name, 0) + 1
        return {
            "plan_count": len(plans),
            "strategy_names": sorted(strategy_counts.keys()),
            "strategy_counts": strategy_counts,
            "total_assignments": sum(len(plan.assignments) for plan in plans),
            "best_plan_id": best_plan.plan_id if best_plan else None,
            "best_strategy": best_plan.strategy_name if best_plan else None,
            "best_score": best_plan.total_score if best_plan else 0.0,
            "average_score": round(mean(scores), 4) if scores else 0.0,
            "total_unassigned_tasks": sum(int(plan.metrics.get("unassigned_task_count", 0)) for plan in plans),
            "plan_details": [
                {
                    "plan_id": plan.plan_id,
                    "strategy_name": plan.strategy_name,
                    "wave_id": plan.metrics.get("wave_id"),
                    "assignment_count": len(plan.assignments),
                    "total_score": plan.total_score,
                    "unassigned_task_count": plan.metrics.get("unassigned_task_count", 0),
                }
                for plan in plans
            ],
        }

    def _allocate_nearest_greedy(
        self,
        wave: TaskWave,
        robots: list[Robot],
        max_tasks_per_robot: int | None = None,
    ) -> SchedulePlan:
        assignments: list[ScheduleAssignment] = []
        robot_load: dict[str, int] = {}
        task_limit = max_tasks_per_robot or self.config.max_tasks_per_robot
        virtual_robots = {robot.robot_id: deepcopy(robot) for robot in robots}
        unassigned: list[str] = []
        sorted_tasks = sorted(
            wave.tasks,
            key=lambda task: (-float(task.metadata.get("effective_priority", 0.0)), task.deadline, task.task_id),
        )
        for task in sorted_tasks:
            candidates = []
            for robot in virtual_robots.values():
                if robot_load.get(robot.robot_id, 0) >= task_limit:
                    continue
                score = score_robot_task_assignment(
                    robot,
                    task,
                    self.config.current_time,
                    {"low_battery_threshold": self.config.low_battery_threshold},
                )
                if score.feasible:
                    candidates.append((estimate_task_distance(robot, task), -score.score, robot.robot_id, robot, score))
            if not candidates:
                unassigned.append(task.task_id)
                continue
            _, _, _, robot, score = sorted(candidates)[0]
            assignments.append(
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    path=None,
                    score=score.score,
                    reason=f"Nearest greedy chose closest feasible robot {robot.robot_id}. {score.reason}",
                )
            )
            robot_load[robot.robot_id] = robot_load.get(robot.robot_id, 0) + 1
            robot.position = deepcopy(task.delivery_location)
        return _build_plan(
            plan_id="plan_nearest_greedy",
            strategy_name="nearest_greedy",
            tasks=wave.tasks,
            assignments=assignments,
            unassigned=unassigned,
            explanation="Nearest greedy assigns each task to the closest feasible unused robot.",
        )

    def _allocate_game_balanced(
        self,
        wave: TaskWave,
        robots: list[Robot],
        max_tasks_per_robot: int | None = None,
    ) -> SchedulePlan:
        assignments: list[ScheduleAssignment] = []
        robot_load: dict[str, int] = {}
        task_limit = max_tasks_per_robot or self.config.max_tasks_per_robot
        virtual_robots = {robot.robot_id: deepcopy(robot) for robot in robots}
        unassigned: list[str] = []
        sorted_tasks = sorted(
            wave.tasks,
            key=lambda task: (-float(task.metadata.get("effective_priority", 0.0)), task.deadline, task.task_id),
        )
        for task in sorted_tasks:
            candidates = []
            for robot in virtual_robots.values():
                if robot_load.get(robot.robot_id, 0) >= task_limit:
                    continue
                score = score_robot_task_assignment(
                    robot,
                    task,
                    self.config.current_time,
                    {"low_battery_threshold": self.config.low_battery_threshold},
                )
                if not score.feasible:
                    continue
                distance = estimate_task_distance(robot, task)
                balance_bonus = min(robot.battery / 100.0, 1.0) * 0.03
                local_load = robot_load.get(robot.robot_id, 0)
                global_load = int(robot.metadata.get("global_task_load", 0))
                global_capacity = int(robot.metadata.get("global_task_capacity", 0) or 0)
                if (
                    self.config.global_load_penalty >= 0.03
                    and global_capacity > 0
                    and global_load >= global_capacity
                ):
                    continue
                balance_bonus -= local_load * self.config.local_load_penalty
                balance_bonus -= global_load * self.config.global_load_penalty
                distance_penalty = min(distance / 100.0, 0.2) * 0.05
                balanced_score = round(max(0.0, score.score + balance_bonus - distance_penalty), 4)
                candidates.append((-balanced_score, distance, robot.robot_id, robot, score, balanced_score))
            if not candidates:
                unassigned.append(task.task_id)
                continue
            _, distance, _, robot, score, balanced_score = sorted(candidates)[0]
            assignments.append(
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    path=None,
                    score=balanced_score,
                    reason=(
                        f"Game-balanced selected robot {robot.robot_id} using utility plus light load/energy "
                        f"balance adjustment; estimated_distance={distance:.1f}. {score.reason}"
                    ),
                )
            )
            robot_load[robot.robot_id] = robot_load.get(robot.robot_id, 0) + 1
            robot.position = deepcopy(task.delivery_location)
        return _build_plan(
            plan_id="plan_game_balanced",
            strategy_name="game_balanced",
            tasks=wave.tasks,
            assignments=assignments,
            unassigned=unassigned,
            explanation="Initial game-balanced strategy maximizes utility while lightly rewarding energy reserve and distance balance.",
        )


def save_allocation_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save MRTA allocation result as JSON and return the generated file path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"mrta_result_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(_to_jsonable(result), file, ensure_ascii=False, indent=2)
    return str(output_path)


def _build_plan(
    plan_id: str,
    strategy_name: str,
    tasks: list[Task],
    assignments: list[ScheduleAssignment],
    unassigned: list[str],
    explanation: str,
) -> SchedulePlan:
    scores = [assignment.score for assignment in assignments]
    return SchedulePlan(
        plan_id=plan_id,
        strategy_name=strategy_name,
        assignments=assignments,
        total_score=round(sum(scores), 4),
        metrics={
            "assigned_task_count": len(assignments),
            "unassigned_task_count": len(unassigned),
            "used_robot_count": len({assignment.robot_id for assignment in assignments}),
            "average_assignment_score": round(mean(scores), 4) if scores else 0.0,
        },
        violations=[f"unassigned_task:{task_id}" for task_id in unassigned],
        explanation=explanation,
    )


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value
