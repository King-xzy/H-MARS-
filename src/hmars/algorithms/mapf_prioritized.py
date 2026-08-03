"""Prioritized MAPF planner for H-MARS schedule assignments."""

from __future__ import annotations

from copy import deepcopy

from hmars.algorithms.reservation_table import ReservationTable
from hmars.algorithms.time_expanded_astar import TimeExpandedAStarPlanner
from hmars.core.exceptions import PathPlanningError
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task, WarehouseMap


class PrioritizedMAPFPlanner:
    """Plan paths sequentially by task priority and reserve each path."""

    def __init__(
        self,
        warehouse_map: WarehouseMap,
        max_time: int = 200,
        allow_wait: bool = True,
        reservation_table: ReservationTable | None = None,
        robot_available_time: dict[str, int] | None = None,
        start_time_floor: int = 0,
    ):
        """Create a prioritized MAPF planner."""

        self.warehouse_map = warehouse_map
        self.max_time = max_time
        self.allow_wait = allow_wait
        self.initial_reservation_table = reservation_table.clone() if reservation_table is not None else None
        self.initial_robot_available_time = dict(robot_available_time or {})
        self.start_time_floor = max(0, int(start_time_floor))

    def plan_for_assignments(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
    ) -> SchedulePlan:
        """Return a copy of the plan with RobotPath values filled when possible."""

        planned_plan = deepcopy(plan)
        robots_by_id = {robot.robot_id: deepcopy(robot) for robot in robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        robot_available_time = {
            robot.robot_id: max(
                self.start_time_floor,
                int(self.initial_robot_available_time.get(robot.robot_id, self.start_time_floor)),
            )
            for robot in robots
        }
        reservation_table = (
            self.initial_reservation_table.clone()
            if self.initial_reservation_table is not None
            else ReservationTable()
        )
        planned_count = 0
        failed_count = 0
        total_distance = 0.0
        max_path_time = 0

        ordered_assignments = self.get_planning_order(planned_plan.assignments, tasks_by_id)
        assignments_by_id = {assignment.task_id: assignment for assignment in planned_plan.assignments}
        for ordered_assignment in ordered_assignments:
            assignment = assignments_by_id[ordered_assignment.task_id]
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None or task is None:
                planned_plan.violations.append(f"path_planning_missing_entity:{assignment.task_id}:{assignment.robot_id}")
                failed_count += 1
                continue
            planner = TimeExpandedAStarPlanner(
                self.warehouse_map,
                reservation_table=reservation_table,
                max_time=self.max_time,
                allow_wait=self.allow_wait,
            )
            start_time = max(
                robot_available_time.get(robot.robot_id, 0),
                assignment.planned_start_time or 0,
            )
            try:
                robot_path = planner.plan_task_path(robot, task, start_time=start_time)
            except PathPlanningError as exc:
                planned_plan.violations.append(f"path_planning_failed:{assignment.task_id}:{assignment.robot_id}:{exc}")
                failed_count += 1
                continue
            assignment.path = robot_path
            assignment.planned_start_time = robot_path.path[0].t if robot_path.path else start_time
            assignment.planned_end_time = robot_path.path[-1].t if robot_path.path else start_time
            reservation_table.reserve_path(robot_path)
            robot.position = deepcopy(task.delivery_location)
            # The final path step belongs to the finishing assignment.  Starting
            # the next task at the same timestamp creates two executable
            # assignments for one robot and lets the execution loop overwrite
            # state according to list order.  The one-tick hand-off keeps the
            # robot calendar unambiguous while preserving spatial continuity.
            robot_available_time[robot.robot_id] = assignment.planned_end_time + 1
            planned_count += 1
            total_distance += robot_path.distance
            max_path_time = max(max_path_time, robot_path.estimated_time)

        self._synchronize_global_schedule(planned_plan)

        planned_plan.metrics.update(
            {
                "planner_name": "prioritized_mapf",
                "path_planned_count": planned_count,
                "path_failed_count": failed_count,
                "total_path_distance": round(total_distance, 4),
                "max_path_time": max_path_time,
            }
        )
        planned_plan.explanation = (
            f"{planned_plan.explanation} Prioritized MAPF planned {planned_count} paths "
            f"and failed {failed_count} assignments using sequential reservations."
        ).strip()
        return planned_plan

    def _synchronize_global_schedule(self, plan: SchedulePlan) -> None:
        """Backfill task timing and per-robot routes after sequential MAPF."""

        if plan.plan_scope != "global":
            return
        assignments_by_task = {assignment.task_id: assignment for assignment in plan.assignments}
        for record in plan.task_records:
            assignment = assignments_by_task.get(record.task_id)
            if assignment is None:
                continue
            record.assigned_robot = assignment.robot_id
            record.status = assignment.status
            record.planned_start_time = assignment.planned_start_time
            record.planned_end_time = assignment.planned_end_time

        assignments_by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in plan.assignments:
            assignments_by_robot.setdefault(assignment.robot_id, []).append(assignment)
        for schedule in plan.robot_schedules:
            robot_assignments = sorted(
                assignments_by_robot.get(schedule.robot_id, []),
                key=lambda item: (item.planned_start_time or 0, item.task_id),
            )
            schedule.task_sequence = [item.task_id for item in robot_assignments]
            schedule.planned_start_time = (
                robot_assignments[0].planned_start_time if robot_assignments else None
            )
            schedule.planned_end_time = (
                robot_assignments[-1].planned_end_time if robot_assignments else None
            )
            route = []
            for assignment in robot_assignments:
                if assignment.path is None:
                    continue
                steps = assignment.path.path
                if route and steps and route[-1] == steps[0]:
                    steps = steps[1:]
                route.extend(steps)
            schedule.route = route
            schedule.status = "path_planned" if route else schedule.status

    def get_planning_order(
        self,
        assignments: list[ScheduleAssignment],
        tasks_by_id: dict[str, Task],
    ) -> list[ScheduleAssignment]:
        """Order assignments by task priority, deadline, and allocation score."""

        return sorted(
            assignments,
            key=lambda assignment: (
                assignment.planned_start_time or 0,
                -tasks_by_id[assignment.task_id].priority if assignment.task_id in tasks_by_id else 0,
                tasks_by_id[assignment.task_id].deadline if assignment.task_id in tasks_by_id else 10**9,
                -assignment.score,
                assignment.task_id,
            ),
        )
