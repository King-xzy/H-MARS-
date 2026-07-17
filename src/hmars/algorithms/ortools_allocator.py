"""Optional OR-Tools CP-SAT allocator with auction fallback."""

from __future__ import annotations

from statistics import mean

from hmars.algorithms.allocation_scoring import score_robot_task_assignment
from hmars.algorithms.auction_allocator import AuctionAllocator
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task


class ORToolsAllocator:
    """Allocate tasks with CP-SAT when OR-Tools is installed."""

    def __init__(self, current_time: int = 0, max_tasks_per_robot: int = 1):
        """Create an optional CP-SAT allocator."""

        self.current_time = current_time
        self.max_tasks_per_robot = max_tasks_per_robot

    def is_available(self) -> bool:
        """Return whether OR-Tools CP-SAT can be imported."""

        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ImportError:
            return False
        return True

    def allocate(self, tasks: list[Task], robots: list[Robot]) -> SchedulePlan:
        """Allocate with CP-SAT or fallback to auction when unavailable or infeasible."""

        if not self.is_available():
            return self._fallback(tasks, robots, "OR-Tools is not installed")
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            return self._fallback(tasks, robots, "OR-Tools import failed")

        feasible_scores: dict[tuple[int, int], float] = {}
        score_records: dict[tuple[int, int], object] = {}
        for robot_index, robot in enumerate(robots):
            for task_index, task in enumerate(tasks):
                score = score_robot_task_assignment(robot, task, self.current_time)
                if score.feasible:
                    feasible_scores[(robot_index, task_index)] = score.score
                    score_records[(robot_index, task_index)] = score

        if not feasible_scores:
            return self._fallback(tasks, robots, "CP-SAT found no feasible robot-task pairs")

        model = cp_model.CpModel()
        variables = {
            key: model.NewBoolVar(f"x_r{key[0]}_t{key[1]}")
            for key in feasible_scores
        }
        for task_index in range(len(tasks)):
            model.Add(sum(var for (r_idx, t_idx), var in variables.items() if t_idx == task_index) <= 1)
        for robot_index in range(len(robots)):
            model.Add(
                sum(var for (r_idx, t_idx), var in variables.items() if r_idx == robot_index)
                <= self.max_tasks_per_robot
            )
        model.Maximize(
            sum(int(feasible_scores[key] * 10000) * variable for key, variable in variables.items())
        )

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 5.0
        status = solver.Solve(model)
        if status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
            return self._fallback(tasks, robots, f"CP-SAT solve status {status}")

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
        return self._build_cp_sat_plan(tasks, assignments, len(feasible_scores))

    def _fallback(self, tasks: list[Task], robots: list[Robot], reason: str) -> SchedulePlan:
        fallback = AuctionAllocator(self.current_time, self.max_tasks_per_robot).allocate(tasks, robots)
        fallback.strategy_name = "ortools_cp_sat_fallback_auction"
        fallback.plan_id = "plan_ortools_cp_sat_fallback_auction"
        fallback.explanation = f"Fell back to auction allocator because {reason}."
        fallback.metrics["fallback_reason"] = reason
        return fallback

    def _build_cp_sat_plan(
        self,
        tasks: list[Task],
        assignments: list[ScheduleAssignment],
        feasible_pair_count: int,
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
            },
            violations=[f"unassigned_task:{task_id}" for task_id in unassigned_tasks],
            explanation="OR-Tools CP-SAT maximized total robot-task utility under assignment constraints.",
        )
