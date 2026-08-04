"""Optional OR-Tools CP-SAT allocator with auction fallback."""

from __future__ import annotations

import time
from statistics import mean

from hmars.algorithms.allocation_scoring import (
    AllocationScoreResult,
    score_robot_task_assignment,
)
from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task


class ORToolsAllocator:
    """Allocate tasks with CP-SAT when OR-Tools is installed."""

    UNASSIGNED_PENALTY = 1_000_000
    HARD_RISK_PENALTY = 100_000
    UTILITY_SCALE = 10_000

    def __init__(
        self,
        current_time: int = 0,
        max_tasks_per_robot: int = 1,
        low_battery_threshold: float = 30.0,
        strict_solver: bool = False,
        max_solve_seconds: float = 5.0,
    ):
        """Create an optional CP-SAT allocator."""

        self.current_time = current_time
        self.max_tasks_per_robot = max_tasks_per_robot
        self.low_battery_threshold = low_battery_threshold
        self.strict_solver = strict_solver
        self.max_solve_seconds = max(0.1, float(max_solve_seconds))

    def is_available(self) -> bool:
        """Return whether OR-Tools CP-SAT can be imported."""

        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ImportError:
            return False
        return True

    def allocate(self, tasks: list[Task], robots: list[Robot]) -> SchedulePlan:
        """Allocate with CP-SAT or fallback to auction when unavailable or infeasible."""

        started = time.perf_counter()
        if not self.is_available():
            return self._unavailable_or_fallback(tasks, robots, "OR-Tools is not installed", started)
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            return self._unavailable_or_fallback(tasks, robots, "OR-Tools import failed", started)

        feasible_scores, score_records, hard_risk_proxy = self._feasible_pair_domain(
            tasks,
            robots,
        )

        if not feasible_scores:
            return self._fallback(
                tasks,
                robots,
                "CP-SAT found no feasible robot-task pairs",
                started,
                solver_status="NO_FEASIBLE_PAIRS",
            )

        model = cp_model.CpModel()
        variables = {
            key: model.NewBoolVar(f"x_r{key[0]}_t{key[1]}")
            for key in feasible_scores
        }
        unassigned = {
            task_index: model.NewBoolVar(f"unassigned_t{task_index}")
            for task_index in range(len(tasks))
        }
        for task_index in range(len(tasks)):
            model.Add(
                sum(var for (r_idx, t_idx), var in variables.items() if t_idx == task_index)
                + unassigned[task_index]
                == 1
            )
        for robot_index in range(len(robots)):
            model.Add(
                sum(var for (r_idx, t_idx), var in variables.items() if r_idx == robot_index)
                <= self.max_tasks_per_robot
            )
        model.Maximize(
            sum(
                (
                    int(feasible_scores[key] * self.UTILITY_SCALE)
                    - hard_risk_proxy[key] * self.HARD_RISK_PENALTY
                )
                * variable
                for key, variable in variables.items()
            )
            - sum(self.UNASSIGNED_PENALTY * variable for variable in unassigned.values())
        )

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.max_solve_seconds
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        status = solver.Solve(model)
        solver_status = solver.StatusName(status)
        if status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
            return self._fallback(
                tasks,
                robots,
                f"CP-SAT solve status {solver_status}",
                started,
                solver_status=solver_status,
            )

        assignments: list[ScheduleAssignment] = []
        for (robot_index, task_index), variable in variables.items():
            if solver.Value(variable) != 1:
                continue
            robot = robots[robot_index]
            task = tasks[task_index]
            score = score_records[(robot_index, task_index)]
            assignments.append(
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=robot.robot_id,
                    path=None,
                    score=score.score,
                    reason=f"CP-SAT selected robot {robot.robot_id} for {task.task_id}. {score.reason}",
                )
            )
        objective = float(solver.ObjectiveValue())
        bound = float(solver.BestObjectiveBound())
        gap = abs(objective - bound) / max(1.0, abs(objective))
        return self._build_cp_sat_plan(
            tasks,
            assignments,
            len(feasible_scores),
            solver_status=solver_status,
            objective_value=objective,
            best_bound=bound,
            relative_gap=gap,
            elapsed_seconds=time.perf_counter() - started,
            hard_risk_pair_count=sum(hard_risk_proxy.values()),
        )

    def _feasible_pair_domain(
        self,
        tasks: list[Task],
        robots: list[Robot],
    ) -> tuple[
        dict[tuple[int, int], float],
        dict[tuple[int, int], AllocationScoreResult],
        dict[tuple[int, int], int],
    ]:
        """Build the only robot-task pairs allowed to become CP-SAT variables."""

        feasible_scores: dict[tuple[int, int], float] = {}
        score_records: dict[tuple[int, int], AllocationScoreResult] = {}
        hard_risk_proxy: dict[tuple[int, int], int] = {}
        for robot_index, robot in enumerate(robots):
            for task_index, task in enumerate(tasks):
                score = score_robot_task_assignment(
                    robot,
                    task,
                    self.current_time,
                    {"low_battery_threshold": self.low_battery_threshold},
                )
                if score.feasible:
                    feasible_scores[(robot_index, task_index)] = score.score
                    score_records[(robot_index, task_index)] = score
                    distance = float(score.components.get("estimated_distance", 0.0))
                    projected_battery = float(robot.battery) - distance * 0.35
                    hard_risk_proxy[(robot_index, task_index)] = int(
                        projected_battery < 10.0
                        or (
                            float(robot.battery) < self.low_battery_threshold
                            and distance > 20.0
                        )
                    )
        return feasible_scores, score_records, hard_risk_proxy

    def _unavailable_or_fallback(
        self,
        tasks: list[Task],
        robots: list[Robot],
        reason: str,
        started: float,
    ) -> SchedulePlan:
        if self.strict_solver:
            raise RuntimeError(f"CP-SAT strict mode requires an available OR-Tools solver: {reason}")
        return self._fallback(
            tasks,
            robots,
            reason,
            started,
            solver_status="UNAVAILABLE",
        )

    def _fallback(
        self,
        tasks: list[Task],
        robots: list[Robot],
        reason: str,
        started: float,
        solver_status: str,
    ) -> SchedulePlan:
        fallback = AuctionAllocator(
            self.current_time,
            self.max_tasks_per_robot,
            self.low_battery_threshold,
        ).allocate(tasks, robots)
        fallback.strategy_name = "ortools_cp_sat_fallback_auction"
        fallback.plan_id = "plan_ortools_cp_sat_fallback_auction"
        fallback.explanation = f"Fell back to auction allocator because {reason}."
        fallback.metrics.update(
            {
                "requested_strategy": "ortools_cp_sat",
                "actual_strategy": "auction_based",
                "solver": "ortools_cp_sat",
                "solver_available": False if solver_status == "UNAVAILABLE" else True,
                "solver_status": solver_status,
                "solver_wall_time_seconds": round(time.perf_counter() - started, 6),
                "fallback_used": True,
                "fallback_reason": reason,
            }
        )
        return fallback

    def _build_cp_sat_plan(
        self,
        tasks: list[Task],
        assignments: list[ScheduleAssignment],
        feasible_pair_count: int,
        *,
        solver_status: str,
        objective_value: float,
        best_bound: float,
        relative_gap: float,
        elapsed_seconds: float,
        hard_risk_pair_count: int,
    ) -> SchedulePlan:
        assigned_task_ids = {assignment.task_id for assignment in assignments}
        unassigned_tasks = [task.task_id for task in tasks if task.task_id not in assigned_task_ids]
        scores = [assignment.score for assignment in assignments]
        return SchedulePlan(
            plan_id="plan_ortools_cp_sat",
            strategy_name="ortools_cp_sat",
            assignments=assignments,
            total_score=round(sum(scores), 4),
            metrics={
                "assigned_task_count": len(assignments),
                "unassigned_task_count": len(unassigned_tasks),
                "used_robot_count": len({assignment.robot_id for assignment in assignments}),
                "average_assignment_score": round(mean(scores), 4) if scores else 0.0,
                "feasible_pair_count": feasible_pair_count,
                "solver": "ortools_cp_sat",
                "requested_strategy": "ortools_cp_sat",
                "actual_strategy": "ortools_cp_sat",
                "solver_available": True,
                "solver_status": solver_status,
                "solver_objective_value": round(objective_value, 4),
                "solver_best_bound": round(best_bound, 4),
                "solver_relative_gap": round(relative_gap, 8),
                "solver_wall_time_seconds": round(elapsed_seconds, 6),
                "hard_risk_proxy_pair_count": hard_risk_pair_count,
                "unassigned_penalty": self.UNASSIGNED_PENALTY,
                "hard_risk_penalty": self.HARD_RISK_PENALTY,
                "utility_scale": self.UTILITY_SCALE,
                "fallback_used": False,
                "fallback_reason": None,
            },
            violations=[f"unassigned_task:{task_id}" for task_id in unassigned_tasks],
            explanation="OR-Tools CP-SAT maximized total robot-task utility under assignment constraints.",
        )
