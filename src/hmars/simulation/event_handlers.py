"""Simulation event handlers and replan trigger generation."""

from __future__ import annotations

import uuid

from hmars.core.enums import EventType, RobotStatus, TaskStatus
from hmars.core.models import SchedulePlan, SimulationEvent
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import EventInjectionResult, ReplanTrigger


class EventHandler:
    """Apply simulation events to runtime state."""

    def handle_event(self, event: SimulationEvent, runtime_store: RuntimeStateStore, plan: SchedulePlan) -> EventInjectionResult:
        """Handle one event safely."""

        affected_robots: list[str] = []
        affected_tasks: list[str] = []
        metadata = dict(event.payload)
        try:
            if event.event_type == EventType.ROBOT_FAULT:
                robot = runtime_store.get_robot(str(event.target_id))
                if robot:
                    robot.status = RobotStatus.FAULT
                    robot.blocked = True
                    robot.fault_reason = event.description
                    affected_robots.append(robot.robot_id)
                    if robot.current_task_id and runtime_store.get_task(robot.current_task_id):
                        metadata["fault_context"] = "task_robot_fault"
                        task = runtime_store.get_task(robot.current_task_id)
                        task.status = TaskStatus.FAILED
                        affected_tasks.append(task.task_id)
                        runtime_store.update_task(task)
                    else:
                        metadata["fault_context"] = "idle_or_non_task_robot_fault"
                    runtime_store.update_robot(robot)
            elif event.event_type == EventType.BATTERY_DROP:
                robot = runtime_store.get_robot(str(event.target_id))
                if robot:
                    drop = abs(float(event.payload.get("drop_amount", event.payload.get("battery_delta", -10))))
                    robot.battery = max(0.0, robot.battery - drop)
                    affected_robots.append(robot.robot_id)
                    if robot.battery < 15:
                        robot.blocked = True
                    runtime_store.update_robot(robot)
            elif event.event_type == EventType.AISLE_BLOCKED:
                blocked_positions = event.payload.get("blocked_cells", event.payload.get("blocked_position", []))
                affected_paths = self._assignments_cross_blocked(plan, blocked_positions)
                metadata["paths_affected"] = sorted({item[0] for item in affected_paths})
                metadata["tasks_affected"] = sorted({item[1] for item in affected_paths})
                affected_robots.extend(metadata["paths_affected"])
                affected_tasks.extend(metadata["tasks_affected"])
            elif event.event_type == EventType.URGENT_ORDER_INSERTED:
                affected_tasks.append(str(event.target_id or "urgent_order"))
            elif event.event_type == EventType.CHARGER_OCCUPIED:
                metadata["charger_id"] = event.target_id
            return EventInjectionResult(
                event_id=event.event_id,
                event_type=event.event_type,
                trigger_time=event.trigger_time,
                applied=True,
                affected_robot_ids=affected_robots,
                affected_task_ids=affected_tasks,
                description=event.description,
                metadata=metadata,
            )
        except Exception as exc:
            return EventInjectionResult(
                event_id=event.event_id,
                event_type=event.event_type,
                trigger_time=event.trigger_time,
                applied=False,
                description=f"Failed to apply event: {exc}",
                metadata={"error": str(exc)},
            )

    def should_trigger_replan(self, event: SimulationEvent, result: EventInjectionResult) -> ReplanTrigger | None:
        """Return replan trigger for events that require replanning."""

        if event.event_type in {EventType.ROBOT_FAULT, EventType.URGENT_ORDER_INSERTED}:
            severity = "critical" if event.event_type == EventType.ROBOT_FAULT else "high"
        elif event.event_type == EventType.AISLE_BLOCKED and result.metadata.get("paths_affected"):
            severity = "high"
        elif event.event_type == EventType.BATTERY_DROP and result.affected_robot_ids:
            severity = "high"
        elif event.event_type == EventType.CHARGER_OCCUPIED:
            severity = "medium"
        else:
            return None
        return ReplanTrigger(
            trigger_id=str(uuid.uuid4()),
            time_step=event.trigger_time,
            event_id=event.event_id,
            reason=f"Replan triggered by {event.event_type}: {event.description}",
            affected_robot_ids=result.affected_robot_ids,
            affected_task_ids=result.affected_task_ids,
            severity=severity,
            metadata=result.metadata,
        )

    def _paths_cross_blocked(self, plan: SchedulePlan, blocked_positions) -> list[str]:
        """Compatibility wrapper returning robots whose planned path is blocked."""

        return sorted({item[0] for item in self._assignments_cross_blocked(plan, blocked_positions)})

    def _assignments_cross_blocked(self, plan: SchedulePlan, blocked_positions) -> list[tuple[str, str]]:
        blocked = set()
        for item in blocked_positions if isinstance(blocked_positions, list) else [blocked_positions]:
            if isinstance(item, dict):
                blocked.add((item.get("x"), item.get("y")))
        affected: list[tuple[str, str]] = []
        for assignment in plan.assignments:
            if not assignment.path:
                continue
            if any((step.position.x, step.position.y) in blocked for step in assignment.path.path):
                affected.append((assignment.robot_id, assignment.task_id))
        return affected
