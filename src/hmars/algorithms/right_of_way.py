"""Right-of-way decisions for H-MARS traffic conflicts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hmars.core.enums import OrderType
from hmars.core.models import Conflict, ScheduleAssignment, Task


@dataclass(frozen=True)
class RightOfWayDecision:
    """Decision for which robot receives priority at a conflict."""

    decision_id: str
    conflict_id: str
    granted_robot_id: str | None
    waiting_robot_ids: list[str]
    reason: str
    priority_scores: dict[str, float]
    recommended_action: str


class RightOfWayManager:
    """Compute right-of-way decisions from task and assignment priority evidence."""

    def compute_robot_priority(
        self,
        robot_id: str,
        assignment: ScheduleAssignment | None,
        task: Task | None,
    ) -> float:
        """Compute right-of-way priority for one robot."""

        if assignment is None or task is None:
            return 0.0
        order_type = str(task.metadata.get("order_type", OrderType.NORMAL.value))
        urgent_boost = 0.25 if order_type == OrderType.URGENT.value else 0.0
        deadline_score = max(0.0, 1.0 - task.deadline / 120.0)
        priority_score = min(task.priority / 10.0, 1.0)
        assignment_score = max(0.0, min(assignment.score, 1.0))
        wait_proxy = float(task.metadata.get("waiting_compensation", 0.0)) * 0.1
        return round(0.4 * priority_score + 0.25 * deadline_score + 0.2 * assignment_score + urgent_boost + wait_proxy, 4)

    def decide_for_conflict(
        self,
        conflict: Conflict,
        assignments: list[ScheduleAssignment],
        tasks: list[Task],
    ) -> RightOfWayDecision:
        """Decide right-of-way for a single conflict."""

        assignments_by_robot = {assignment.robot_id: assignment for assignment in assignments}
        tasks_by_id = {task.task_id: task for task in tasks}
        scores: dict[str, float] = {}
        for robot_id in conflict.robot_ids:
            assignment = assignments_by_robot.get(robot_id)
            task = tasks_by_id.get(assignment.task_id) if assignment else None
            scores[robot_id] = self.compute_robot_priority(robot_id, assignment, task)
        granted = max(scores, key=scores.get) if scores and max(scores.values()) > 0 else None
        waiting = sorted(robot_id for robot_id in conflict.robot_ids if robot_id != granted)
        if conflict.conflict_type in {"vertex", "edge", "narrow_aisle", "narrow_aisle_opposite"}:
            action = "priority_pass" if granted else "manual_review"
        elif conflict.conflict_type in {"charger_zone", "workstation_congestion"}:
            action = "wait" if granted else "manual_review"
        else:
            action = "reroute"
        return RightOfWayDecision(
            decision_id=f"row_{conflict.conflict_id}",
            conflict_id=conflict.conflict_id,
            granted_robot_id=granted,
            waiting_robot_ids=waiting,
            reason=f"Granted {granted} based on priority, deadline, urgency, and assignment score.",
            priority_scores=scores,
            recommended_action=action,
        )

    def decide_all(
        self,
        conflicts: list[Conflict],
        assignments: list[ScheduleAssignment],
        tasks: list[Task],
    ) -> list[RightOfWayDecision]:
        """Create right-of-way decisions for all conflicts."""

        return [self.decide_for_conflict(conflict, assignments, tasks) for conflict in conflicts]
