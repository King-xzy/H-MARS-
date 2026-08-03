"""Rule violation checker for schedule plans."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any

from hmars.core.enums import RobotStatus
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task, WarehouseState
from hmars.rag.schemas import RetrievedRule, RuleCheckResult, RuleViolation


class RuleChecker:
    """Check plans against structured warehouse rules and metrics."""

    def __init__(self, low_battery_threshold: float = 30.0, long_distance_threshold: float = 15.0):
        """Create rule checker."""

        self.low_battery_threshold = low_battery_threshold
        self.long_distance_threshold = long_distance_threshold

    def check_plan(
        self,
        plan: SchedulePlan,
        state: WarehouseState,
        tasks: list[Task],
        retrieved_rules: list[RetrievedRule],
    ) -> RuleCheckResult:
        """Run all deterministic rule checks for one plan."""

        robots_by_id = {robot.robot_id: robot for robot in state.robots}
        tasks_by_id = {task.task_id: task for task in tasks}
        violations: list[RuleViolation] = []
        for assignment in plan.assignments:
            robot = robots_by_id.get(assignment.robot_id)
            task = tasks_by_id.get(assignment.task_id)
            if robot is None:
                violations.append(self._violation(plan, "general", retrieved_rules, "medium", "manual_review", f"Robot not found: {assignment.robot_id}", assignment=assignment))
                continue
            if task is None:
                violations.append(self._violation(plan, "general", retrieved_rules, "medium", "manual_review", f"Task not found: {assignment.task_id}", robot=robot, assignment=assignment))
                continue
            violations.extend(self.check_fault_robot_assignment(plan, assignment, robot, retrieved_rules))
            violations.extend(self.check_low_battery_long_distance(plan, assignment, robot, retrieved_rules))
            violations.extend(self.check_payload_capacity(plan, assignment, robot, task, retrieved_rules))
            violations.extend(self.check_fragile_congestion(plan, assignment, task, retrieved_rules))
        violations.extend(self.check_urgent_priority(plan, tasks, retrieved_rules))
        violations.extend(self.check_narrow_aisle_conflict(plan, retrieved_rules))
        violations.extend(self.check_charging_priority(plan, retrieved_rules))
        violations.extend(self.check_congestion_penalty(plan, retrieved_rules))
        return self._build_result(plan, retrieved_rules, violations)

    def check_fault_robot_assignment(self, plan: SchedulePlan, assignment: ScheduleAssignment, robot: Robot, rules: list[RetrievedRule]) -> list[RuleViolation]:
        if robot.status in {RobotStatus.FAULT, RobotStatus.OFFLINE, "fault", "offline"}:
            return [
                self._violation(
                    plan,
                    "robot_status",
                    rules,
                    "critical",
                    "reassign_task",
                    f"Robot {robot.robot_id} is {robot.status} but assigned to task {assignment.task_id}.",
                    robot=robot,
                    assignment=assignment,
                )
            ]
        return []

    def check_low_battery_long_distance(self, plan: SchedulePlan, assignment: ScheduleAssignment, robot: Robot, rules: list[RetrievedRule]) -> list[RuleViolation]:
        distance = assignment.path.distance if assignment.path else float(plan.metrics.get("total_estimated_distance", 0))
        battery = self._battery_at_assignment_start(plan, assignment, robot)
        if battery < self.low_battery_threshold and distance > self.long_distance_threshold:
            return [
                self._violation(
                    plan,
                    "battery",
                    rules,
                    "high",
                    "charge_first",
                    f"Robot {robot.robot_id} planned battery {battery:.1f}% is below threshold for long distance {distance:.1f}.",
                    robot=robot,
                    assignment=assignment,
                    evidence={"battery_at_planned_start": battery, "distance": distance},
                )
            ]
        return []

    def check_payload_capacity(self, plan: SchedulePlan, assignment: ScheduleAssignment, robot: Robot, task: Task, rules: list[RetrievedRule]) -> list[RuleViolation]:
        if task.required_payload > robot.max_payload:
            return [
                self._violation(
                    plan,
                    "payload",
                    rules,
                    "high",
                    "reassign_task",
                    f"Task {task.task_id} payload {task.required_payload:.1f} exceeds robot {robot.robot_id} capacity {robot.max_payload:.1f}.",
                    robot=robot,
                    task=task,
                    assignment=assignment,
                )
            ]
        return []

    def check_fragile_congestion(self, plan: SchedulePlan, assignment: ScheduleAssignment, task: Task, rules: list[RetrievedRule]) -> list[RuleViolation]:
        order_type = str(task.metadata.get("order_type", "")).lower()
        path_risk = float(assignment.path.congestion_risk if assignment.path else 0.0)
        related_conflicts = [
            detail
            for detail in plan.metrics.get("traffic_conflict_details", [])
            if assignment.robot_id in detail.get("robot_ids", [])
            and (assignment.planned_start_time is None or detail.get("time_step", -1) >= assignment.planned_start_time)
            and (assignment.planned_end_time is None or detail.get("time_step", -1) <= assignment.planned_end_time)
        ]
        if order_type == "fragile" and (path_risk >= 0.5 or related_conflicts):
            return [
                self._violation(
                    plan,
                    "fragile",
                    rules,
                    "medium",
                    "reroute",
                    f"Fragile task {task.task_id} has task-local congestion risk {path_risk:.2f} and {len(related_conflicts)} related conflicts.",
                    task=task,
                    assignment=assignment,
                    evidence={"path_congestion_risk": path_risk, "related_conflict_count": len(related_conflicts)},
                )
            ]
        return []

    def _battery_at_assignment_start(
        self,
        plan: SchedulePlan,
        assignment: ScheduleAssignment,
        robot: Robot,
    ) -> float:
        """Use the global schedule's post-charge battery evidence when available."""

        schedule = next(
            (item for item in plan.robot_schedules if item.robot_id == assignment.robot_id),
            None,
        )
        if schedule is None or assignment.planned_start_time is None:
            return float(robot.battery)
        embedded_actions = [
            action
            for action in schedule.charging_actions
            if assignment.planned_end_time is not None
            and int(assignment.planned_start_time)
            <= int(action.planned_end_time)
            <= int(assignment.planned_end_time)
        ]
        if embedded_actions:
            return float(
                max(
                    embedded_actions,
                    key=lambda action: action.planned_end_time,
                ).battery_after
            )
        points = [
            point
            for point in schedule.battery_curve
            if point.time_step <= assignment.planned_start_time
        ]
        if not points:
            return float(robot.battery)
        return float(max(points, key=lambda point: point.time_step).battery)

    def check_urgent_priority(self, plan: SchedulePlan, tasks: list[Task], rules: list[RetrievedRule]) -> list[RuleViolation]:
        assigned_task_ids = {assignment.task_id for assignment in plan.assignments}
        unassigned_ids = {
            violation.split(":", 1)[1]
            for violation in plan.violations
            if isinstance(violation, str) and violation.startswith("unassigned_task:")
        }
        plan_scope_ids = assigned_task_ids | unassigned_ids
        scoped_tasks = [task for task in tasks if not plan_scope_ids or task.task_id in plan_scope_ids]
        urgent = [task for task in scoped_tasks if task.priority >= 4 or str(task.metadata.get("order_type", "")).lower() == "urgent"]
        unassigned_urgent = [task for task in urgent if task.task_id in unassigned_ids]
        if urgent and unassigned_urgent and int(plan.metrics.get("unassigned_task_count", len(unassigned_urgent))) > 0:
            return [
                self._violation(
                    plan,
                    "priority",
                    rules,
                    "high",
                    "adjust_priority",
                    f"{len(unassigned_urgent)} urgent or high-priority tasks in the current plan scope are not assigned in plan {plan.plan_id}.",
                    task=unassigned_urgent[0],
                    evidence={"unassigned_urgent_task_ids": [task.task_id for task in unassigned_urgent[:10]]},
                )
            ]
        return []

    def check_narrow_aisle_conflict(self, plan: SchedulePlan, rules: list[RetrievedRule]) -> list[RuleViolation]:
        narrow_count = int(plan.metrics.get("traffic_narrow_aisle_conflict_count", plan.metrics.get("narrow_aisle_conflict_count", 0)))
        text_has_violation = any("narrow aisle" in violation.lower() or "窄通道" in violation for violation in plan.violations)
        if narrow_count > 0 or text_has_violation:
            return [
                self._violation(
                    plan,
                    "traffic",
                    rules,
                    "high",
                    "reroute",
                    f"Narrow aisle conflict detected count={narrow_count}.",
                    evidence={"narrow_aisle_conflict_count": narrow_count},
                )
            ]
        return []

    def check_charging_priority(self, plan: SchedulePlan, rules: list[RetrievedRule]) -> list[RuleViolation]:
        low = int(plan.metrics.get("energy_low_battery_robot_count", 0))
        queue = int(plan.metrics.get("queue_for_charging_count", 0))
        charge_now = int(plan.metrics.get("charge_now_count", 0))
        if low > 0 and (queue >= low or charge_now == 0):
            severity = "high" if queue >= low and charge_now == 0 else "medium"
            return [
                self._violation(
                    plan,
                    "charging",
                    rules,
                    severity,
                    "charge_first",
                    f"Low-battery robots exist ({low}) but charge_now={charge_now}, queue_for_charging={queue}.",
                    evidence={"low_battery_robot_count": low, "queue_for_charging_count": queue, "charge_now_count": charge_now},
                )
            ]
        return []

    def check_congestion_penalty(self, plan: SchedulePlan, rules: list[RetrievedRule]) -> list[RuleViolation]:
        severity = float(plan.metrics.get("traffic_severity_score", 0))
        has_congestion_cost = "congestion_summary" in plan.metrics or "rule_congestion_checked" in plan.metrics
        if severity >= 5 and not has_congestion_cost:
            return [
                self._violation(
                    plan,
                    "congestion",
                    rules,
                    "medium",
                    "warn",
                    f"Traffic severity {severity:.1f} is high and congestion penalty evidence is missing.",
                    evidence={"traffic_severity_score": severity},
                )
            ]
        return []

    def check_replan_required_events(self, plan: SchedulePlan, rules: list[RetrievedRule]) -> list[RuleViolation]:
        """Do not turn a derived planner recommendation into a rule breach.

        ``recommended_next_step`` is an action selected from already observed
        evidence.  Feeding it back as a new critical violation creates a
        circular duplicate and can make an otherwise feasible plan fail hard
        validation.  Actual event-trigger rules and structural violations are
        checked at their authoritative sources instead.
        """

        return []

    def _build_result(self, plan: SchedulePlan, rules: list[RetrievedRule], violations: list[RuleViolation]) -> RuleCheckResult:
        severity_weights = {"low": 0.03, "medium": 0.08, "high": 0.16, "critical": 0.32}
        penalty = sum(severity_weights.get(violation.severity, 0.07) for violation in violations)
        type_diversity_penalty = min(0.12, 0.02 * len({violation.rule_type for violation in violations}))
        penalty += type_diversity_penalty
        compliance = max(0.0, min(1.0, 1.0 - penalty))
        critical_count = sum(1 for violation in violations if violation.severity == "critical")
        warning_count = sum(1 for violation in violations if violation.severity in {"low", "medium"})
        type_counts = Counter(violation.rule_type for violation in violations)
        explanation = (
            f"Rule check for plan {plan.plan_id}: {len(violations)} violations, "
            f"{critical_count} critical, compliance_score={compliance:.3f}."
        )
        return RuleCheckResult(
            plan_id=plan.plan_id,
            retrieved_rules=rules,
            violations=violations,
            compliance_score=round(compliance, 4),
            violation_count=len(violations),
            critical_violation_count=critical_count,
            warning_count=warning_count,
            summary={"violation_type_counts": dict(type_counts)},
            explanation=explanation,
        )

    def _violation(
        self,
        plan: SchedulePlan,
        rule_type: str,
        rules: list[RetrievedRule],
        severity: str,
        action: str,
        description: str,
        robot: Robot | None = None,
        task: Task | None = None,
        assignment: ScheduleAssignment | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> RuleViolation:
        rule_id = self._rule_id_for_type(rule_type, rules)
        merged_evidence = dict(evidence or {})
        if assignment:
            merged_evidence.update({"assignment_robot_id": assignment.robot_id, "assignment_task_id": assignment.task_id})
        return RuleViolation(
            violation_id=str(uuid.uuid4()),
            rule_id=rule_id,
            rule_type=rule_type,
            severity=severity,
            plan_id=plan.plan_id,
            robot_id=robot.robot_id if robot else None,
            task_id=task.task_id if task else assignment.task_id if assignment else None,
            description=description,
            evidence=merged_evidence,
            recommended_action=action,
            confidence=1.0,
        )

    def _rule_id_for_type(self, rule_type: str, rules: list[RetrievedRule]) -> str:
        for rule in rules:
            if rule.chunk.rule_type == rule_type:
                return rule.chunk.rule_id
        return f"fallback_{rule_type}_rule"
