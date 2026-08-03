"""Auction-based MRTA allocator for H-MARS."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from hmars.algorithms.allocation_scoring import score_robot_task_assignment
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task


@dataclass(frozen=True)
class RobotBid:
    """Bid submitted by one robot for one task."""

    bid_id: str
    robot_id: str
    task_id: str
    feasible: bool
    score: float
    estimated_distance: float
    reason: str
    components: dict[str, Any]


class AuctionAllocator:
    """Assign tasks by selecting highest scoring feasible robot bids."""

    def __init__(
        self,
        current_time: int = 0,
        max_tasks_per_robot: int = 1,
        low_battery_threshold: float = 30.0,
    ):
        """Create an auction allocator for one planning cycle."""

        self.current_time = current_time
        self.max_tasks_per_robot = max_tasks_per_robot
        self.low_battery_threshold = low_battery_threshold

    def generate_bids(self, tasks: list[Task], robots: list[Robot]) -> list[RobotBid]:
        """Generate robot bids for every robot-task pair."""

        bids: list[RobotBid] = []
        for task in tasks:
            for robot in robots:
                score_result = score_robot_task_assignment(
                    robot,
                    task,
                    self.current_time,
                    {"low_battery_threshold": self.low_battery_threshold},
                )
                bids.append(
                    RobotBid(
                        bid_id=f"bid_{robot.robot_id}_{task.task_id}",
                        robot_id=robot.robot_id,
                        task_id=task.task_id,
                        feasible=score_result.feasible,
                        score=score_result.score,
                        estimated_distance=float(score_result.components["estimated_distance"]),
                        reason=score_result.reason,
                        components=score_result.components,
                    )
                )
        return bids

    def allocate(self, tasks: list[Task], robots: list[Robot]) -> SchedulePlan:
        """Allocate tasks by greedily accepting highest-value feasible bids."""

        bids = self.generate_bids(tasks, robots)
        feasible_bids = sorted(
            [bid for bid in bids if bid.feasible],
            key=lambda bid: (-bid.score, bid.estimated_distance, bid.task_id, bid.robot_id),
        )
        tasks_by_id = {task.task_id: task for task in tasks}
        assigned_tasks: set[str] = set()
        robot_load: dict[str, int] = {}
        assignments: list[ScheduleAssignment] = []

        for bid in feasible_bids:
            if bid.task_id in assigned_tasks:
                continue
            if robot_load.get(bid.robot_id, 0) >= self.max_tasks_per_robot:
                continue
            task = tasks_by_id[bid.task_id]
            assignments.append(
                ScheduleAssignment(
                    task_id=task.task_id,
                    order_id=task.order_id,
                    robot_id=bid.robot_id,
                    path=None,
                    score=bid.score,
                    reason=f"Auction selected highest feasible bid {bid.bid_id}. {bid.reason}",
                )
            )
            assigned_tasks.add(bid.task_id)
            robot_load[bid.robot_id] = robot_load.get(bid.robot_id, 0) + 1

        return _build_plan(
            strategy_name="auction_based",
            plan_id="plan_auction_based",
            tasks=tasks,
            assignments=assignments,
            bids=bids,
            explanation="Auction allocator selected the highest scoring feasible bids under one-task-per-robot limits.",
        )


def _build_plan(
    strategy_name: str,
    plan_id: str,
    tasks: list[Task],
    assignments: list[ScheduleAssignment],
    bids: list[RobotBid],
    explanation: str,
) -> SchedulePlan:
    assigned_task_ids = {assignment.task_id for assignment in assignments}
    unassigned_tasks = [task.task_id for task in tasks if task.task_id not in assigned_task_ids]
    scores = [assignment.score for assignment in assignments]
    total_distance = sum(
        bid.estimated_distance
        for bid in bids
        if any(assignment.task_id == bid.task_id and assignment.robot_id == bid.robot_id for assignment in assignments)
    )
    return SchedulePlan(
        plan_id=plan_id,
        strategy_name=strategy_name,
        assignments=assignments,
        total_score=round(sum(scores), 4),
        metrics={
            "assigned_task_count": len(assignments),
            "unassigned_task_count": len(unassigned_tasks),
            "used_robot_count": len({assignment.robot_id for assignment in assignments}),
            "average_assignment_score": round(mean(scores), 4) if scores else 0.0,
            "total_estimated_distance": round(total_distance, 4),
            "infeasible_bid_count": sum(not bid.feasible for bid in bids),
        },
        violations=[f"unassigned_task:{task_id}" for task_id in unassigned_tasks],
        explanation=explanation,
    )
