"""Unified MRTA allocation facade for H-MARS."""

from __future__ import annotations

import json
import hashlib
import math
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.allocation_scoring import (
    estimate_task_distance,
    required_robot_id_for_task,
    score_robot_task_assignment,
)
from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.charger_selection import (
    ReachableCharger,
    rank_reachable_chargers,
)
from hmars.algorithms.charging_physics import (
    PHYSICAL_CHARGING_POLICY,
    required_charging_steps,
)
from hmars.algorithms.ortools_allocator import ORToolsAllocator
from hmars.core.enums import ChargerStatus, RobotStatus, TaskStatus
from hmars.core.models import (
    BatteryPoint,
    Charger,
    ChargingAction,
    GlobalSchedulePlan,
    GlobalTaskRecord,
    Position,
    Robot,
    RobotTaskSequence,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    TaskWave,
    WarehouseMap,
)
from hmars.core.output_paths import resolve_output_path
from hmars.core.resource_capacity import (
    physical_charger_capacity_for,
    resource_capacity_map,
)
from hmars.utils.geometry import manhattan_distance
from hmars.utils.time_utils import utc_now_str


_SUPPORTED_STRATEGIES = {
    "nearest_greedy",
    "auction_based",
    "ortools_cp_sat",
    "game_balanced",
    "deadline_aware",
    "energy_reserve",
    "minmax_load",
    "local_search_repair",
}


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
    enforce_global_task_capacity: bool = False
    enable_ortools: bool = True
    strict_solver: bool = False
    ortools_max_solve_seconds: float = 5.0


class _ChargingResourceCalendar:
    """Capacity-aware charging reservations shared by every wave in a plan."""

    def __init__(
        self,
        capacities: dict[tuple[int, int], int] | None = None,
        charger_capacities: dict[str, int] | None = None,
    ):
        self.capacities = {
            (int(location[0]), int(location[1])): max(1, int(capacity))
            for location, capacity in (capacities or {}).items()
        }
        self.occupancy: dict[tuple[int, int, int], int] = {}
        self.charger_capacities = {
            str(charger_id): max(1, int(capacity))
            for charger_id, capacity in (charger_capacities or {}).items()
        }
        self.charger_occupancy: dict[tuple[str, int], int] = {}

    @classmethod
    def from_warehouse_map(
        cls,
        warehouse_map: WarehouseMap | None,
        chargers: list[Charger] | None = None,
    ) -> "_ChargingResourceCalendar":
        if warehouse_map is None:
            return cls()
        capacities, _ = resource_capacity_map(
            warehouse_map,
            chargers or (),
            defaults={"charging_zone": 1},
        )
        charging_locations = {
            (int(position.x), int(position.y))
            for position in warehouse_map.charging_zones
        }
        physical_chargers = tuple(chargers or ())
        charger_id_counts = Counter(
            str(charger.charger_id) for charger in physical_chargers
        )
        registered_locations = {
            (int(position.x), int(position.y))
            for position in warehouse_map.charging_zones
        }
        return cls(
            {
                location: capacities.get(location, 1)
                for location in charging_locations
            },
            {
                str(charger.charger_id): physical_charger_capacity_for(
                    warehouse_map.metadata,
                    (int(charger.position.x), int(charger.position.y)),
                    1,
                )
                for charger in physical_chargers
                if charger_id_counts[str(charger.charger_id)] == 1
                and (int(charger.position.x), int(charger.position.y))
                in registered_locations
                and ChargerStatus(charger.status) == ChargerStatus.AVAILABLE
            },
        )

    def reserve_earliest(
        self,
        *,
        origin: Position,
        zones: list[Position],
        earliest_departure: int,
        duration: int,
    ) -> tuple[Position, int, int] | None:
        """Reserve the earliest-finish slot across all charging locations.

        Charging intervals are half open.  When travel is required, the
        immediately preceding arrival step is reserved as capacity occupancy
        so the execution engine can place the robot before charging begins.
        """

        candidates: list[tuple[int, int, int, int, int, Position, int]] = []
        for zone in zones:
            travel_time = int(manhattan_distance(origin, zone))
            approach_buffer = 1 if travel_time > 0 else 0
            earliest_start = (
                max(0, int(earliest_departure))
                + travel_time
                + approach_buffer
            )
            start_time = self._first_available_start(
                zone,
                earliest_start,
                max(1, int(duration)),
                approach_buffer,
            )
            end_time = start_time + max(1, int(duration))
            candidates.append(
                (
                    end_time,
                    start_time,
                    travel_time,
                    int(zone.x),
                    int(zone.y),
                    zone,
                    approach_buffer,
                )
            )
        if not candidates:
            return None
        (
            end_time,
            start_time,
            _,
            _,
            _,
            zone,
            approach_buffer,
        ) = min(candidates, key=lambda item: item[:5])
        location = (int(zone.x), int(zone.y))
        for time_step in range(start_time - approach_buffer, end_time):
            key = (location[0], location[1], time_step)
            self.occupancy[key] = self.occupancy.get(key, 0) + 1
        return deepcopy(zone), start_time, end_time

    def reserve_physical_earliest(
        self,
        *,
        origin: Position,
        candidates: tuple[ReachableCharger, ...],
        earliest_departure: int,
        battery_before: float,
        target_battery: float,
    ) -> tuple[ReachableCharger, int, int, int] | None:
        """Reserve an eligible physical charger using its registered rate.

        Static A* has already removed unavailable, unregistered, and
        unreachable resources.  The calendar then chooses the earliest finish
        across those eligible chargers, with distance and charger identity as
        deterministic tie breakers.  This is an MRTA-stage estimate; MAPF
        recomputes the interval from the post-approach battery before it makes
        the path schedule authoritative.
        """

        options: list[
            tuple[
                int,
                int,
                int,
                str,
                int,
                int,
                ReachableCharger,
                int,
                int,
            ]
        ] = []
        for candidate in candidates:
            duration = required_charging_steps(
                battery_before,
                target_battery,
                candidate.charger.charging_rate,
            )
            if duration <= 0:
                continue
            travel_time = int(candidate.path_distance)
            approach_buffer = 1 if travel_time > 0 else 0
            earliest_start = (
                max(0, int(earliest_departure))
                + travel_time
                + approach_buffer
            )
            start_time = self._first_available_physical_start(
                candidate.charger.position,
                candidate.charger.charger_id,
                earliest_start,
                duration,
                approach_buffer,
            )
            end_time = start_time + duration
            options.append(
                (
                    end_time,
                    start_time,
                    travel_time,
                    candidate.charger.charger_id,
                    int(candidate.charger.position.x),
                    int(candidate.charger.position.y),
                    candidate,
                    approach_buffer,
                    duration,
                )
            )
        if not options:
            return None
        (
            end_time,
            start_time,
            _,
            _,
            _,
            _,
            selected,
            approach_buffer,
            duration,
        ) = min(options, key=lambda item: item[:6])
        location = (
            int(selected.charger.position.x),
            int(selected.charger.position.y),
        )
        for time_step in range(start_time - approach_buffer, end_time):
            key = (location[0], location[1], time_step)
            self.occupancy[key] = self.occupancy.get(key, 0) + 1
        for time_step in range(start_time, end_time):
            key = (str(selected.charger.charger_id), time_step)
            self.charger_occupancy[key] = (
                self.charger_occupancy.get(key, 0) + 1
            )
        return selected, start_time, end_time, duration

    def _first_available_physical_start(
        self,
        zone: Position,
        charger_id: str,
        earliest_start: int,
        duration: int,
        approach_buffer: int,
    ) -> int:
        """Find a slot satisfying both cell and physical-device capacity."""

        location = (int(zone.x), int(zone.y))
        location_capacity = self.capacities.get(location, 1)
        physical_capacity = self.charger_capacities.get(str(charger_id), 1)
        start_time = max(0, int(earliest_start))
        while True:
            location_occupied = any(
                self.occupancy.get(
                    (location[0], location[1], time_step),
                    0,
                )
                >= location_capacity
                for time_step in range(
                    start_time - approach_buffer,
                    start_time + duration,
                )
            )
            charger_occupied = any(
                self.charger_occupancy.get(
                    (str(charger_id), time_step),
                    0,
                )
                >= physical_capacity
                for time_step in range(start_time, start_time + duration)
            )
            if not location_occupied and not charger_occupied:
                return start_time
            start_time += 1

    def _first_available_start(
        self,
        zone: Position,
        earliest_start: int,
        duration: int,
        approach_buffer: int,
    ) -> int:
        location = (int(zone.x), int(zone.y))
        capacity = self.capacities.get(location, 1)
        start_time = max(0, int(earliest_start))
        while True:
            occupied = any(
                self.occupancy.get((location[0], location[1], time_step), 0)
                >= capacity
                for time_step in range(
                    start_time - approach_buffer,
                    start_time + duration,
                )
            )
            if not occupied:
                return start_time
            start_time += 1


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
            if strategy not in _SUPPORTED_STRATEGIES:
                continue
            plan = self._allocate_one_strategy(
                wave,
                robots,
                strategy,
                self.config.max_tasks_per_robot,
            )
            _attach_required_robot_constraint_audit(
                plan,
                wave.tasks,
                robots,
                self.config.low_battery_threshold,
            )
            plan.plan_id = f"{plan.plan_id}_{wave.wave_id}"
            plan.metrics["wave_id"] = wave.wave_id
            plan.metrics["wave_type"] = wave.metadata.get("wave_type")
            _attach_strategy_provenance(plan, strategy)
            plans.append(plan)
        return plans

    def allocate_waves(
        self,
        waves: list[TaskWave],
        robots: list[Robot],
        warehouse_map: WarehouseMap | None = None,
        chargers: list[Charger] | None = None,
    ) -> list[SchedulePlan]:
        """Generate one repository-wide candidate per MRTA strategy.

        ``allocate_wave`` remains the backwards-compatible single-wave API. This
        method carries robot position, battery, and availability forward between
        waves so a candidate represents the complete WES task horizon.
        """

        if not waves:
            return []
        return [
            self._allocate_global_strategy(
                strategy,
                waves,
                robots,
                warehouse_map,
                chargers,
            )
            for strategy in self.config.strategies
            if strategy in _SUPPORTED_STRATEGIES
        ]

    def _allocate_global_strategy(
        self,
        strategy: str,
        waves: list[TaskWave],
        robots: list[Robot],
        warehouse_map: WarehouseMap | None,
        chargers: list[Charger] | None,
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
        charging_action_audit: list[dict[str, Any]] = []
        charging_calendar = _ChargingResourceCalendar.from_warehouse_map(
            warehouse_map,
            chargers,
        )
        task_records: list[GlobalTaskRecord] = []
        assignments: list[ScheduleAssignment] = []
        actual_strategies: dict[str, str] = {}
        wave_strategy_provenance: dict[str, dict[str, Any]] = {}
        task_strategy_provenance: dict[str, dict[str, Any]] = {}
        required_robot_constraint_unassigned: list[dict[str, Any]] = []
        battery_model = BatteryModel()
        operational_robot_count = sum(RobotStatus(robot.status) == RobotStatus.IDLE for robot in robots)
        global_task_capacity = math.ceil(
            sum(len(wave.tasks) for wave in waves) / max(operational_robot_count, 1)
        )

        # Most strategies preserve WES wave precedence.  Deadline-aware is the
        # explicit exception: it builds one global earliest-deadline sequence
        # so an early-deadline task is not trapped behind an overflow wave that
        # merely appeared earlier in the WES list.
        pending_waves = list(
            _deadline_ordered_task_waves(waves)
            if strategy == "deadline_aware"
            else sorted(waves, key=lambda item: item.created_time)
        )
        dispatch_sequence = 0
        while pending_waves:
            wave = (
                _pop_release_aware_deadline_wave(
                    pending_waves,
                    {
                        robot_id: available_time
                        for robot_id, available_time in robot_available_time.items()
                        if RobotStatus(virtual_robots[robot_id].status)
                        == RobotStatus.IDLE
                    },
                )
                if strategy == "deadline_aware"
                else pending_waves.pop(0)
            )
            dispatch_sequence += 1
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
                charging_calendar,
                chargers,
                charging_action_audit,
            )
            # The per-wave allocator receives deep-copied robots.  Persist the
            # absolute cross-wave clock on each copy so deadline projection is
            # based on the real queue accumulated by previous waves/charges.
            for robot_id, robot in virtual_robots.items():
                robot.metadata["planning_available_time"] = int(
                    robot_available_time[robot_id]
                )
            max_tasks = self._global_wave_capacity(wave, list(virtual_robots.values()))
            wave_plan = self._allocate_one_strategy(
                wave,
                list(virtual_robots.values()),
                strategy,
                max_tasks,
            )
            required_robot_audit = _attach_required_robot_constraint_audit(
                wave_plan,
                wave.tasks,
                list(virtual_robots.values()),
                self.config.low_battery_threshold,
            )
            required_robot_constraint_unassigned.extend(
                required_robot_audit["unassigned"]
            )
            _attach_strategy_provenance(wave_plan, strategy)
            actual_strategy = str(wave_plan.metrics.get("actual_strategy") or wave_plan.strategy_name)
            actual_strategies[wave.wave_id] = actual_strategy
            invocation_provenance = {
                "requested_strategy": strategy,
                "actual_strategy": actual_strategy,
                "solver_available": wave_plan.metrics.get("solver_available"),
                "solver_status": wave_plan.metrics.get("solver_status"),
                "solver_relative_gap": wave_plan.metrics.get("solver_relative_gap"),
                "solver_wall_time_seconds": wave_plan.metrics.get("solver_wall_time_seconds"),
                "fallback_used": bool(wave_plan.metrics.get("fallback_used", False)),
                "fallback_reason": wave_plan.metrics.get("fallback_reason"),
                "required_robot_assignment_count": required_robot_audit["constraint_count"],
                "required_robot_constraint_satisfied_count": required_robot_audit["satisfied_count"],
                "required_robot_constraint_unassigned": required_robot_audit["unassigned"],
                "required_robot_assignment_override_count": 0,
            }
            source_task_ids = [task.task_id for task in wave.tasks]
            for source_task in wave.tasks:
                task_strategy_provenance[source_task.task_id] = {
                    **invocation_provenance,
                    "source_wave_id": wave.wave_id,
                    "dispatch_sequence": dispatch_sequence,
                    "release_time": _task_release_time(
                        source_task,
                        wave.created_time,
                    ),
                }
            existing_provenance = wave_strategy_provenance.get(wave.wave_id)
            if existing_provenance is None:
                wave_strategy_provenance[wave.wave_id] = {
                    **invocation_provenance,
                    "invocation_count": 1,
                    "task_ids": source_task_ids,
                }
            else:
                existing_provenance["invocation_count"] = int(
                    existing_provenance.get("invocation_count", 1)
                ) + 1
                existing_provenance.setdefault("task_ids", []).extend(
                    source_task_ids
                )
                existing_provenance["required_robot_assignment_count"] = int(
                    existing_provenance.get("required_robot_assignment_count", 0)
                ) + int(required_robot_audit["constraint_count"])
                existing_provenance[
                    "required_robot_constraint_satisfied_count"
                ] = int(
                    existing_provenance.get(
                        "required_robot_constraint_satisfied_count", 0
                    )
                ) + int(required_robot_audit["satisfied_count"])
                existing_provenance.setdefault(
                    "required_robot_constraint_unassigned", []
                ).extend(required_robot_audit["unassigned"])
                existing_provenance["solver_wall_time_seconds"] = round(
                    float(existing_provenance.get("solver_wall_time_seconds") or 0.0)
                    + float(invocation_provenance.get("solver_wall_time_seconds") or 0.0),
                    6,
                )
                existing_provenance["fallback_used"] = bool(
                    existing_provenance.get("fallback_used", False)
                    or invocation_provenance.get("fallback_used", False)
                )
            assigned_by_task = {item.task_id: item for item in wave_plan.assignments}
            tasks_by_id = {task.task_id: task for task in wave.tasks}

            for assignment in wave_plan.assignments:
                robot = virtual_robots[assignment.robot_id]
                task = tasks_by_id[assignment.task_id]
                tentative_energy = battery_model.estimate_consumption(robot, task, assignment)
                if not tentative_energy.feasible and warehouse_map is not None and warehouse_map.charging_zones:
                    target_battery = 100.0
                    action = self._schedule_charging_action(
                        robot=robot,
                        earliest_departure=robot_available_time[robot.robot_id],
                        target_battery=target_battery,
                        warehouse_map=warehouse_map,
                        calendar=charging_calendar,
                        chargers=chargers,
                        audit_records=charging_action_audit,
                        reason=(
                            "Mid-wave charge required before energy-infeasible "
                            f"task {task.task_id}."
                        ),
                    )
                    if action is not None:
                        charging_actions[robot.robot_id].append(action)
                        robot.position = deepcopy(action.charging_position)
                        robot.battery = target_battery
                        robot_available_time[robot.robot_id] = action.planned_end_time
                        battery_curves[robot.robot_id].append(
                            BatteryPoint(
                                time_step=action.planned_end_time,
                                battery=target_battery,
                                source="planned_charge",
                            )
                        )
                task_release_time = _task_release_time(task, wave.created_time)
                start_time = max(
                    robot_available_time[robot.robot_id],
                    wave.created_time,
                    task_release_time,
                )
                estimated_distance = estimate_task_distance(robot, task)
                duration = _grid_travel_steps(estimated_distance)
                end_time = start_time + duration
                assignment.wave_id = wave.wave_id
                assignment.planned_start_time = start_time
                assignment.planned_end_time = end_time
                assignment.status = TaskStatus.ASSIGNED

                energy = battery_model.estimate_consumption(robot, task, assignment)
                robot.position = deepcopy(task.delivery_location)
                robot.battery = max(0.0, energy.remaining_battery)
                robot.assigned_task_id = None
                # MAPF and the execution engine treat each grid edge as one
                # tick.  The next assignment starts one tick after the final
                # path sample to avoid two active assignments at the hand-off.
                robot_available_time[robot.robot_id] = end_time + 1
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
                        release_time=_task_release_time(task, wave.created_time),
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
                status=(
                    "planned"
                    if RobotStatus(robot.status) == RobotStatus.IDLE
                    else f"ineligible_{RobotStatus(robot.status).value}"
                ),
            )
            for robot in robots
        ]
        assigned_task_ids = {assignment.task_id for assignment in assignments}
        all_task_ids = [task.task_id for wave in waves for task in wave.tasks]
        unassigned = [task_id for task_id in all_task_ids if task_id not in assigned_task_ids]
        required_robot_constraint_count = sum(
            1
            for wave in waves
            for task in wave.tasks
            if required_robot_id_for_task(task)
        )
        scores = [assignment.score for assignment in assignments]
        unique_actual_strategies = sorted(set(actual_strategies.values()))
        global_actual_strategy = (
            unique_actual_strategies[0]
            if len(unique_actual_strategies) == 1
            else "mixed"
        )
        fallback_used = any(
            bool(item.get("fallback_used"))
            for item in wave_strategy_provenance.values()
        )
        global_strategy_label = global_actual_strategy
        if strategy == "ortools_cp_sat" and fallback_used:
            global_strategy_label = (
                "ortools_cp_sat_fallback_auction"
                if unique_actual_strategies == ["auction_based"]
                else "ortools_cp_sat_mixed_fallback"
            )
        assignment_fingerprint = build_assignment_fingerprint(assignments)
        return GlobalSchedulePlan(
            plan_id=f"global_{global_strategy_label}",
            strategy_name=global_strategy_label,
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
                "requested_strategy": strategy,
                "actual_strategy": global_actual_strategy,
                "actual_strategy_by_wave": actual_strategies,
                "strategy_provenance_by_wave": wave_strategy_provenance,
                "strategy_provenance_by_task": task_strategy_provenance,
                "solver_available": all(
                    item.get("solver_available") is not False
                    for item in wave_strategy_provenance.values()
                ),
                "solver_status": sorted(
                    {
                        str(item.get("solver_status"))
                        for item in wave_strategy_provenance.values()
                        if item.get("solver_status") is not None
                    }
                ),
                "solver_wall_time_seconds": round(
                    sum(
                        float(item.get("solver_wall_time_seconds") or 0.0)
                        for item in wave_strategy_provenance.values()
                    ),
                    6,
                ),
                "fallback_used": fallback_used,
                "fallback_reason": sorted(
                    {
                        str(item.get("fallback_reason"))
                        for item in wave_strategy_provenance.values()
                        if item.get("fallback_reason")
                    }
                ),
                "assignment_fingerprint": assignment_fingerprint,
                "mrta_global_load_penalty": self.config.global_load_penalty,
                "mrta_local_load_penalty": self.config.local_load_penalty,
                "mrta_global_task_capacity_enforced": (
                    self.config.enforce_global_task_capacity
                ),
                "global_deadline_ordering": strategy == "deadline_aware",
                "deadline_release_policy": (
                    "non_idling_earliest_deadline_among_released"
                    if strategy == "deadline_aware"
                    else None
                ),
                "time_semantics": "absolute_tick_one_grid_edge_per_step",
                "required_robot_assignment_count": required_robot_constraint_count,
                "required_robot_assignment_override_count": 0,
                "required_robot_constraint_satisfied_count": (
                    required_robot_constraint_count
                    - len(required_robot_constraint_unassigned)
                ),
                "required_robot_constraint_unassigned": (
                    required_robot_constraint_unassigned
                ),
                "required_robot_constraint_enforcement": (
                    "pre_solver_feasible_pair_hard_constraint"
                ),
                "mrta_charging_resource_mode": (
                    "legacy_map_only"
                    if chargers is None
                    else "physical_registry"
                    if chargers
                    else "authoritative_empty_registry"
                ),
                "mrta_physical_charger_registry_authoritative": (
                    chargers is not None
                ),
                "mrta_registered_charger_count": (
                    None if chargers is None else len(chargers)
                ),
                "mrta_charging_physics_policy": (
                    PHYSICAL_CHARGING_POLICY
                    if chargers is not None
                    else "legacy_declared_unit_duration_compatibility"
                ),
                "mrta_charging_action_audit": charging_action_audit,
                "mrta_physical_charging_action_count": sum(
                    item.get("status") == "scheduled_physical_charge"
                    for item in charging_action_audit
                ),
                "mrta_legacy_charging_action_count": sum(
                    item.get("status") == "scheduled_legacy_charge"
                    for item in charging_action_audit
                ),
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
                self.config.low_battery_threshold,
            ).allocate(wave.tasks, robots)
        if strategy == "ortools_cp_sat":
            if not self.config.enable_ortools:
                if self.config.strict_solver:
                    raise RuntimeError(
                        "CP-SAT strict mode requested while enable_ortools is false"
                    )
                fallback = AuctionAllocator(
                    self.config.current_time,
                    max_tasks_per_robot,
                    self.config.low_battery_threshold,
                ).allocate(wave.tasks, robots)
                fallback.plan_id = "plan_ortools_cp_sat_fallback_auction"
                fallback.strategy_name = "ortools_cp_sat_fallback_auction"
                fallback.metrics.update(
                    {
                        "requested_strategy": "ortools_cp_sat",
                        "actual_strategy": "auction_based",
                        "solver_available": False,
                        "solver_status": "DISABLED",
                        "solver_wall_time_seconds": 0.0,
                        "fallback_used": True,
                        "fallback_reason": "enable_ortools is false",
                    }
                )
                return fallback
            return ORToolsAllocator(
                self.config.current_time,
                max_tasks_per_robot,
                self.config.low_battery_threshold,
                strict_solver=self.config.strict_solver,
                max_solve_seconds=self.config.ortools_max_solve_seconds,
            ).allocate(wave.tasks, robots)
        if strategy == "game_balanced":
            return self._allocate_game_balanced(wave, robots, max_tasks_per_robot)
        if strategy == "deadline_aware":
            return self._allocate_ranked_strategy(
                wave,
                robots,
                max_tasks_per_robot,
                strategy_name="deadline_aware",
            )
        if strategy == "energy_reserve":
            return self._allocate_ranked_strategy(
                wave,
                robots,
                max_tasks_per_robot,
                strategy_name="energy_reserve",
            )
        if strategy == "minmax_load":
            return self._allocate_ranked_strategy(
                wave,
                robots,
                max_tasks_per_robot,
                strategy_name="minmax_load",
            )
        if strategy == "local_search_repair":
            return self._allocate_local_search_repair(
                wave,
                robots,
                max_tasks_per_robot,
            )
        raise ValueError(f"Unsupported MRTA strategy: {strategy}")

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
        charging_calendar: "_ChargingResourceCalendar",
        chargers: list[Charger] | None,
        charging_action_audit: list[dict[str, Any]],
    ) -> None:
        """Make scheduled charging explicit before a robot enters another wave."""

        for robot in robots.values():
            status = RobotStatus(robot.status)
            if status in {RobotStatus.FAULT, RobotStatus.OFFLINE, RobotStatus.BUSY}:
                continue
            if status != RobotStatus.CHARGING and robot.battery >= 45.0:
                continue
            target_battery = 90.0
            action = self._schedule_charging_action(
                robot=robot,
                earliest_departure=max(
                    available_time[robot.robot_id],
                    wave_time,
                ),
                target_battery=target_battery,
                warehouse_map=warehouse_map,
                calendar=charging_calendar,
                chargers=chargers,
                audit_records=charging_action_audit,
                reason=(
                    "Pre-wave energy reserve recovery for the global task "
                    "sequence."
                ),
            )
            if action is None:
                continue
            charging_actions[robot.robot_id].append(action)
            robot.battery = target_battery
            robot.status = RobotStatus.IDLE
            robot.position = deepcopy(action.charging_position)
            available_time[robot.robot_id] = action.planned_end_time
            battery_curves[robot.robot_id].append(
                BatteryPoint(
                    time_step=action.planned_end_time,
                    battery=target_battery,
                    source="planned_charge",
                )
            )

    @staticmethod
    def _schedule_charging_action(
        *,
        robot: Robot,
        earliest_departure: int,
        target_battery: float,
        warehouse_map: WarehouseMap | None,
        calendar: "_ChargingResourceCalendar",
        chargers: list[Charger] | None,
        audit_records: list[dict[str, Any]],
        reason: str,
    ) -> ChargingAction | None:
        """Reserve the earliest capacity-feasible half-open charging slot.

        The one-tick approach buffer is reserved only when the robot must move
        into the charging cell.  It matches the execution engine's ordering:
        the robot reaches the charger on the preceding path step and begins
        charging at the next time step.
        """

        if chargers is not None:
            if warehouse_map is None or not chargers:
                audit_records.append(
                    {
                        "robot_id": robot.robot_id,
                        "status": "physical_charge_not_scheduled",
                        "reason": (
                            "warehouse_map_missing"
                            if warehouse_map is None
                            else "authoritative_charger_registry_empty"
                        ),
                        "physical_rate_validated": False,
                        "registered_charger_count": len(chargers),
                    }
                )
                return None
            eligible = rank_reachable_chargers(
                robot.position,
                chargers,
                warehouse_map,
            )
            reservation = calendar.reserve_physical_earliest(
                origin=robot.position,
                candidates=eligible,
                earliest_departure=max(0, int(earliest_departure)),
                battery_before=float(robot.battery),
                target_battery=float(target_battery),
            )
            if reservation is None:
                audit_records.append(
                    {
                        "robot_id": robot.robot_id,
                        "status": "physical_charge_not_scheduled",
                        "reason": "no_available_registered_reachable_charger",
                        "physical_rate_validated": False,
                        "registered_charger_count": len(chargers),
                    }
                )
                return None
            selected, start_time, end_time, duration = reservation
            action = ChargingAction(
                planned_start_time=start_time,
                planned_end_time=end_time,
                battery_before=round(robot.battery, 4),
                battery_after=target_battery,
                charging_position=deepcopy(selected.charger.position),
                charger_id=selected.charger.charger_id,
                reason=reason,
            )
            audit_records.append(
                {
                    "robot_id": robot.robot_id,
                    "charger_id": selected.charger.charger_id,
                    "charging_position": selected.charger.position.model_dump(
                        mode="json"
                    ),
                    "status": "scheduled_physical_charge",
                    "battery_before": round(float(robot.battery), 4),
                    "battery_after": round(float(target_battery), 4),
                    "charging_rate": float(selected.charger.charging_rate),
                    "mrta_estimated_required_charging_steps": duration,
                    "planned_start_time": start_time,
                    "planned_end_time": end_time,
                    "static_path_distance": selected.path_distance,
                    "eligible_charger_count": len(eligible),
                    "selection_policy": (
                        "mrta_earliest_estimated_finish_physical_rate_v1"
                    ),
                    "eligibility_policy": selected.policy,
                    "rate_source": "physical_charger_registry",
                    "physical_rate_validated": True,
                    "duration_stage": "mrta_pre_path_estimate",
                    "final_duration_authority": (
                        "mapf_post_approach_battery_recalculation"
                    ),
                }
            )
            return action

        zones = list(warehouse_map.charging_zones) if warehouse_map else []
        if not zones:
            return None
        duration = max(1, math.ceil(target_battery - robot.battery))
        reservation = calendar.reserve_earliest(
            origin=robot.position,
            zones=zones,
            earliest_departure=max(0, int(earliest_departure)),
            duration=duration,
        )
        if reservation is None:
            return None
        zone, start_time, end_time = reservation
        action = ChargingAction(
            planned_start_time=start_time,
            planned_end_time=end_time,
            battery_before=round(robot.battery, 4),
            battery_after=target_battery,
            charging_position=deepcopy(zone),
            reason=reason,
        )
        audit_records.append(
            {
                "robot_id": robot.robot_id,
                "charger_id": None,
                "charging_position": zone.model_dump(mode="json"),
                "status": "scheduled_legacy_charge",
                "battery_before": round(float(robot.battery), 4),
                "battery_after": round(float(target_battery), 4),
                "required_charging_steps": duration,
                "planned_start_time": start_time,
                "planned_end_time": end_time,
                "rate_source": "legacy_implicit_unit_rate",
                "physical_rate_validated": False,
            }
        )
        return action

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
                    self.config.enforce_global_task_capacity
                    and global_capacity > 0
                    and global_load + local_load >= global_capacity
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

    def _allocate_ranked_strategy(
        self,
        wave: TaskWave,
        robots: list[Robot],
        max_tasks_per_robot: int,
        *,
        strategy_name: str,
    ) -> SchedulePlan:
        """Generate deterministic deadline, energy, or min-max-load candidates."""

        if strategy_name == "deadline_aware":
            sorted_tasks = sorted(
                wave.tasks,
                key=lambda task: (
                    task.deadline,
                    -float(task.metadata.get("effective_priority", task.priority)),
                    task.task_id,
                ),
            )
        else:
            sorted_tasks = sorted(
                wave.tasks,
                key=lambda task: (
                    -float(task.metadata.get("effective_priority", task.priority)),
                    task.deadline,
                    task.task_id,
                ),
            )

        assignments: list[ScheduleAssignment] = []
        virtual_robots = {robot.robot_id: deepcopy(robot) for robot in robots}
        robot_load = {robot.robot_id: 0 for robot in robots}
        robot_work = {robot.robot_id: 0.0 for robot in robots}
        robot_available_time = {
            robot.robot_id: max(
                self.config.current_time,
                _planning_available_time(
                    robot,
                    self.config.current_time,
                ),
            )
            for robot in robots
        }
        unassigned: list[str] = []
        for task in sorted_tasks:
            candidates: list[tuple[tuple[Any, ...], Robot, Any, float, float]] = []
            for robot in virtual_robots.values():
                load = robot_load.get(robot.robot_id, 0)
                if load >= max_tasks_per_robot:
                    continue
                scored = score_robot_task_assignment(
                    robot,
                    task,
                    self.config.current_time,
                    {"low_battery_threshold": self.config.low_battery_threshold},
                )
                if not scored.feasible:
                    continue
                distance = estimate_task_distance(robot, task)
                travel_steps = _grid_travel_steps(distance)
                projected_battery = max(0.0, float(robot.battery) - distance * 0.35)
                projected_start = max(
                    robot_available_time[robot.robot_id],
                    _task_release_time(task, wave.created_time),
                    wave.created_time,
                )
                projected_finish = projected_start + travel_steps
                if strategy_name == "deadline_aware":
                    rank = (
                        max(0.0, projected_finish - task.deadline),
                        projected_finish,
                        distance,
                        -scored.score,
                        robot.robot_id,
                    )
                elif strategy_name == "energy_reserve":
                    rank = (
                        -projected_battery,
                        load,
                        distance,
                        -scored.score,
                        robot.robot_id,
                    )
                else:
                    rank = (
                        load,
                        robot_work[robot.robot_id],
                        distance,
                        -scored.score,
                        robot.robot_id,
                    )
                candidates.append((rank, robot, scored, distance, projected_battery))
            if not candidates:
                unassigned.append(task.task_id)
                continue
            _, robot, scored, distance, projected_battery = min(candidates, key=lambda item: item[0])
            assignments.append(
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    score=scored.score,
                    reason=(
                        f"{strategy_name} selected robot {robot.robot_id}; "
                        f"distance={distance:.1f}, projected_battery={projected_battery:.1f}."
                    ),
                )
            )
            robot_load[robot.robot_id] += 1
            selected_start = max(
                robot_available_time[robot.robot_id],
                _task_release_time(task, wave.created_time),
                wave.created_time,
            )
            selected_steps = _grid_travel_steps(distance)
            selected_finish = selected_start + selected_steps
            robot_available_time[robot.robot_id] = selected_finish + 1
            robot_work[robot.robot_id] += selected_steps
            robot.position = deepcopy(task.delivery_location)
            robot.battery = projected_battery

        plan = _build_plan(
            plan_id=f"plan_{strategy_name}",
            strategy_name=strategy_name,
            tasks=wave.tasks,
            assignments=assignments,
            unassigned=unassigned,
            explanation=(
                "Deadline-aware insertion minimizes predicted lateness."
                if strategy_name == "deadline_aware"
                else "Energy-reserve allocation maximizes deterministic post-task battery margin."
                if strategy_name == "energy_reserve"
                else "Min-max-load allocation first minimizes queue length and estimated robot work."
            ),
        )
        loads = list(robot_load.values())
        plan.metrics.update(
            {
                "maximum_robot_task_load": max(loads, default=0),
                "minimum_robot_task_load": min(loads, default=0),
                "load_range": max(loads, default=0) - min(loads, default=0),
                "estimated_robot_work": {
                    robot_id: round(value, 4)
                    for robot_id, value in sorted(robot_work.items())
                },
                "projected_robot_available_time": {
                    robot_id: int(value)
                    for robot_id, value in sorted(robot_available_time.items())
                },
                "time_semantics": "absolute_tick_one_grid_edge_per_step",
            }
        )
        return plan

    def _allocate_local_search_repair(
        self,
        wave: TaskWave,
        robots: list[Robot],
        max_tasks_per_robot: int,
    ) -> SchedulePlan:
        """Repair a deterministic min-max seed with pairwise assignment swaps."""

        seed = self._allocate_ranked_strategy(
            wave,
            robots,
            max_tasks_per_robot,
            strategy_name="minmax_load",
        )
        repaired = deepcopy(seed)
        robots_by_id = {robot.robot_id: robot for robot in robots}
        tasks_by_id = {task.task_id: task for task in wave.tasks}
        repair_moves = 0
        ordered = sorted(repaired.assignments, key=lambda item: item.task_id)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                if left.robot_id == right.robot_id:
                    continue
                left_robot = robots_by_id[left.robot_id]
                right_robot = robots_by_id[right.robot_id]
                left_task = tasks_by_id[left.task_id]
                right_task = tasks_by_id[right.task_id]
                left_on_right = score_robot_task_assignment(
                    right_robot,
                    left_task,
                    self.config.current_time,
                    {"low_battery_threshold": self.config.low_battery_threshold},
                )
                right_on_left = score_robot_task_assignment(
                    left_robot,
                    right_task,
                    self.config.current_time,
                    {"low_battery_threshold": self.config.low_battery_threshold},
                )
                if not left_on_right.feasible or not right_on_left.feasible:
                    continue
                before = (
                    estimate_task_distance(left_robot, left_task)
                    + estimate_task_distance(right_robot, right_task)
                )
                after = (
                    estimate_task_distance(right_robot, left_task)
                    + estimate_task_distance(left_robot, right_task)
                )
                if after + 1e-9 >= before:
                    continue
                left.robot_id, right.robot_id = right.robot_id, left.robot_id
                left.score = left_on_right.score
                right.score = right_on_left.score
                left.reason = f"local_search_repair swapped assignment to reduce static travel by {before - after:.1f}."
                right.reason = f"local_search_repair swapped assignment to reduce static travel by {before - after:.1f}."
                repair_moves += 1

        repaired.plan_id = "plan_local_search_repair"
        repaired.strategy_name = "local_search_repair"
        repaired.total_score = round(sum(item.score for item in repaired.assignments), 4)
        repaired.metrics.update(
            {
                "requested_strategy": "local_search_repair",
                "actual_strategy": "local_search_repair",
                "local_search_pair_swap_count": repair_moves,
                "seed_strategy": "minmax_load",
                "assignment_fingerprint": build_assignment_fingerprint(repaired.assignments),
            }
        )
        repaired.explanation = (
            "Local-search repair starts from the min-max-load candidate and applies only "
            f"deterministic feasible pair swaps; accepted swaps={repair_moves}."
        )
        return repaired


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
            "requested_strategy": strategy_name,
            "actual_strategy": strategy_name,
            "fallback_used": False,
            "fallback_reason": None,
            "assignment_fingerprint": build_assignment_fingerprint(assignments),
        },
        violations=[f"unassigned_task:{task_id}" for task_id in unassigned],
        explanation=explanation,
    )


def _task_release_time(task: Task, fallback: int = 0) -> int:
    """Return the order release time propagated by WES metadata."""

    value = task.metadata.get("release_time", task.metadata.get("created_time", fallback))
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, int(fallback))


def _planning_available_time(robot: Robot, fallback: int = 0) -> int:
    """Return the absolute allocator clock carried across global waves."""

    value = robot.metadata.get("planning_available_time", fallback)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, int(fallback))


def _grid_travel_steps(distance: float) -> int:
    """Use the MAPF/execution contract: one grid edge consumes one tick."""

    return max(0, int(math.ceil(max(0.0, float(distance)))))


def _deadline_ordered_task_waves(waves: list[TaskWave]) -> list[TaskWave]:
    """Flatten WES waves into one auditable global earliest-deadline order.

    The returned singleton views retain their source ``wave_id``.  Only the
    planning order changes; task identity and WES provenance stay intact.
    """

    work_items: list[tuple[tuple[Any, ...], TaskWave, Task]] = []
    for wave_index, wave in enumerate(waves):
        for task_index, task in enumerate(wave.tasks):
            release_time = _task_release_time(task, wave.created_time)
            key = (
                int(task.deadline),
                release_time,
                -float(task.metadata.get("effective_priority", task.priority)),
                wave_index,
                task_index,
                task.task_id,
            )
            work_items.append((key, wave, task))

    ordered: list[TaskWave] = []
    for sequence_index, (_, source_wave, task) in enumerate(
        sorted(work_items, key=lambda item: item[0]),
        start=1,
    ):
        release_time = _task_release_time(task, source_wave.created_time)
        ordered.append(
            TaskWave(
                wave_id=source_wave.wave_id,
                tasks=[task],
                strategy=source_wave.strategy,
                created_time=max(source_wave.created_time, release_time),
                metadata={
                    **source_wave.metadata,
                    "task_count": 1,
                    "source_wave_id": source_wave.wave_id,
                    "global_deadline_sequence": sequence_index,
                },
            )
        )
    return ordered


def _pop_release_aware_deadline_wave(
    pending: list[TaskWave],
    robot_available_time: dict[str, int],
) -> TaskWave:
    """Pop the next non-idling EDD task view from ``pending``.

    At least one currently released task is dispatched before considering a
    future release.  When none is released, selecting the nearest release is
    the only necessary idle advance.  This prevents a future tight deadline
    from reserving an otherwise usable robot unconditionally.
    """

    if not pending:
        raise ValueError("pending deadline work cannot be empty")
    frontier = min(robot_available_time.values(), default=0)
    released_indices = [
        index
        for index, wave in enumerate(pending)
        if int(wave.created_time) <= int(frontier)
    ]
    candidate_indices = released_indices or list(range(len(pending)))

    def key(index: int) -> tuple[Any, ...]:
        wave = pending[index]
        task = wave.tasks[0]
        release_time = _task_release_time(task, wave.created_time)
        if released_indices:
            return (
                int(task.deadline),
                release_time,
                -float(task.metadata.get("effective_priority", task.priority)),
                str(task.task_id),
            )
        return (
            release_time,
            int(task.deadline),
            -float(task.metadata.get("effective_priority", task.priority)),
            str(task.task_id),
        )

    selected_index = min(candidate_indices, key=key)
    return pending.pop(selected_index)


def build_assignment_fingerprint(assignments: list[ScheduleAssignment] | list[dict[str, Any]]) -> str:
    """Return a stable structural fingerprint without using a score or plan id."""

    rows = []
    for item in assignments:
        if isinstance(item, ScheduleAssignment):
            task_id = item.task_id
            robot_id = item.robot_id
            wave_id = item.wave_id
        else:
            task_id = item.get("task_id")
            robot_id = item.get("robot_id")
            wave_id = item.get("wave_id")
        rows.append((str(wave_id or ""), str(task_id or ""), str(robot_id or "")))
    payload = json.dumps(sorted(rows), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _attach_required_robot_constraint_audit(
    plan: SchedulePlan,
    tasks: list[Task],
    robots: list[Robot],
    low_battery_threshold: float,
) -> dict[str, Any]:
    """Record, without mutating assignments, physical-ownership enforcement.

    Runtime replanning marks picked tasks with ``required_robot_id``.  A
    transfer to another robot would require an explicit hand-off operation,
    which H-MARS does not currently model.  The common pair-feasibility gate
    therefore excludes every non-owner before any MRTA strategy constructs
    bids, rankings, local-search moves, or CP-SAT decision variables.
    """

    required_by_task = {
        task.task_id: required_robot_id
        for task in tasks
        if (required_robot_id := required_robot_id_for_task(task)) is not None
    }
    assignments_by_task = {
        assignment.task_id: assignment for assignment in plan.assignments
    }
    robots_by_id = {robot.robot_id: robot for robot in robots}
    tasks_by_id = {task.task_id: task for task in tasks}
    satisfied = 0
    unassigned = []
    for task_id, required_robot_id in sorted(required_by_task.items()):
        assignment = assignments_by_task.get(task_id)
        if assignment is not None and assignment.robot_id == required_robot_id:
            satisfied += 1
            continue
        required_robot = robots_by_id.get(required_robot_id)
        if required_robot is None:
            reason_code = "required_robot_not_present"
            reason = f"Required robot {required_robot_id} is not in the planning state."
        else:
            score = score_robot_task_assignment(
                required_robot,
                tasks_by_id[task_id],
                context={"low_battery_threshold": low_battery_threshold},
            )
            if not score.feasible:
                reason_code = "required_robot_infeasible"
                reason = score.reason
            else:
                reason_code = "required_robot_capacity_or_solver_unassigned"
                reason = (
                    "The required robot is pair-feasible but its bounded task "
                    "capacity or the solver's unassigned decision prevented assignment."
                )
        unassigned.append(
            {
                "task_id": task_id,
                "required_robot_id": required_robot_id,
                "reason_code": reason_code,
                "reason": reason,
            }
        )
    plan.metrics["required_robot_assignment_count"] = len(required_by_task)
    plan.metrics["required_robot_constraint_satisfied_count"] = satisfied
    plan.metrics["required_robot_constraint_unassigned"] = unassigned
    plan.metrics["required_robot_assignment_override_count"] = 0
    plan.metrics["required_robot_constraint_enforcement"] = (
        "pre_solver_feasible_pair_hard_constraint"
    )
    return {
        "constraint_count": len(required_by_task),
        "satisfied_count": satisfied,
        "unassigned": unassigned,
    }


def _attach_strategy_provenance(plan: SchedulePlan, requested_strategy: str) -> None:
    """Normalize requested/actual strategy evidence on every candidate."""

    metrics = plan.metrics
    metrics.setdefault("requested_strategy", requested_strategy)
    actual = str(metrics.get("actual_strategy") or plan.strategy_name)
    if actual == "ortools_cp_sat_fallback_auction":
        actual = "auction_based"
    metrics["actual_strategy"] = actual
    metrics.setdefault("fallback_used", "fallback" in plan.strategy_name)
    metrics.setdefault("fallback_reason", None)
    metrics["assignment_fingerprint"] = build_assignment_fingerprint(plan.assignments)


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value
