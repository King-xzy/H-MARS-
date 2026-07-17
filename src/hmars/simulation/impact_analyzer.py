"""Runtime event impact analysis for bounded local replanning."""

from __future__ import annotations

from dataclasses import dataclass

from hmars.core.enums import RobotStatus, TaskStatus
from hmars.core.models import SchedulePlan
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import ReplanTrigger, RuntimeTaskState


@dataclass(frozen=True)
class ReplanImpact:
    """Minimal task and robot scope invalidated by one runtime event."""

    affected_task_ids: tuple[str, ...]
    affected_robot_ids: tuple[str, ...]
    candidate_robot_ids: tuple[str, ...]
    reason: str


class ImpactAnalyzer:
    """Translate an event trigger into a bounded local planning scope."""

    def __init__(self, max_helper_robots: int = 2):
        self.max_helper_robots = max(0, int(max_helper_robots))

    def analyze(
        self,
        trigger: ReplanTrigger,
        current_plan: SchedulePlan,
        runtime_store: RuntimeStateStore,
        remaining_tasks: list[RuntimeTaskState],
    ) -> ReplanImpact:
        remaining = {task.task_id: task for task in remaining_tasks if task.status != TaskStatus.COMPLETED}
        requested = set(trigger.affected_task_ids)
        affected_robots = set(trigger.affected_robot_ids)

        for task in remaining.values():
            if task.order_id in requested:
                requested.add(task.task_id)
        expand_robot_sequence = bool(trigger.metadata.get("fault_context")) or (
            bool(affected_robots) and not requested and not trigger.metadata.get("paths_affected")
        )
        if expand_robot_sequence:
            for assignment in current_plan.assignments:
                if assignment.robot_id in affected_robots and assignment.task_id in remaining:
                    requested.add(assignment.task_id)

        if not requested and trigger.event_id is None:
            requested.update(remaining)

        if not requested and trigger.metadata.get("charger_id"):
            low_battery = sorted(
                (
                    robot
                    for robot in runtime_store.robots.values()
                    if robot.status != RobotStatus.FAULT and robot.current_task_id and robot.battery < 45.0
                ),
                key=lambda robot: robot.battery,
            )
            for robot in low_battery[:1]:
                affected_robots.add(robot.robot_id)
                requested.add(str(robot.current_task_id))

        affected_tasks = tuple(sorted(task_id for task_id in requested if task_id in remaining))
        for task_id in affected_tasks:
            robot_id = remaining[task_id].assigned_robot_id
            if robot_id:
                affected_robots.add(robot_id)

        healthy = [
            robot
            for robot in runtime_store.robots.values()
            if robot.status != RobotStatus.FAULT and not robot.blocked
        ]
        candidates = {
            robot.robot_id
            for robot in healthy
            if robot.robot_id in affected_robots
        }
        helpers = sorted(
            (robot for robot in healthy if robot.robot_id not in candidates),
            key=lambda robot: (robot.current_task_id is not None, -robot.battery, robot.robot_id),
        )
        candidates.update(robot.robot_id for robot in helpers[: self.max_helper_robots])
        return ReplanImpact(
            affected_task_ids=affected_tasks,
            affected_robot_ids=tuple(sorted(affected_robots)),
            candidate_robot_ids=tuple(sorted(candidates)),
            reason=f"event_scope:{trigger.event_id or trigger.trigger_id}",
        )
