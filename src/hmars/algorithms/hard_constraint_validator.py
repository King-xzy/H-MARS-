"""Hard feasibility validation separated from soft game utility scoring."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from hmars.core.models import SchedulePlan, Task


@dataclass(frozen=True)
class HardViolation:
    """One execution-blocking schedule defect with machine-readable evidence."""

    code: str
    message: str
    task_id: str | None = None
    robot_ids: tuple[str, ...] = ()
    evidence: dict[str, Any] | None = None


@dataclass(frozen=True)
class HardConstraintResult:
    """Feasibility result consumed before soft-score ranking."""

    plan_id: str
    feasible: bool
    hard_violations: tuple[HardViolation, ...]
    checked_constraints: tuple[str, ...]


class HardConstraintValidator:
    """Validate collisions, reachability, energy, rules, and resource capacity."""

    checked_constraints = (
        "collision_free",
        "all_tasks_reachable",
        "energy_feasible",
        "no_severe_rule_violation",
        "resource_capacity_feasible",
    )

    def validate(
        self,
        plan: SchedulePlan,
        context: dict[str, Any] | None = None,
    ) -> HardConstraintResult:
        """Return execution feasibility without changing the soft utility score."""

        context = context or {}
        tasks = [task for task in context.get("tasks", []) if isinstance(task, Task)]
        expected_task_ids = {task.task_id for task in tasks}
        if plan.task_records:
            expected_task_ids = {record.task_id for record in plan.task_records}
        assigned_task_ids = {assignment.task_id for assignment in plan.assignments}
        violations: list[HardViolation] = []

        for task_id in sorted(expected_task_ids - assigned_task_ids):
            violations.append(
                HardViolation(
                    code="unreachable_or_unassigned_task",
                    task_id=task_id,
                    message=f"Task {task_id} is not covered by the executable plan.",
                )
            )
        for assignment in plan.assignments:
            if assignment.path is None:
                violations.append(
                    HardViolation(
                        code="unreachable_task",
                        task_id=assignment.task_id,
                        robot_ids=(assignment.robot_id,),
                        message=f"Task {assignment.task_id} has no executable route.",
                    )
                )

        collision_count = int(plan.metrics.get("traffic_vertex_conflict_count", 0)) + int(
            plan.metrics.get("traffic_edge_conflict_count", 0)
        )
        if collision_count:
            violations.append(
                HardViolation(
                    code="collision",
                    message=f"Plan contains {collision_count} vertex/edge collisions.",
                    evidence={"collision_count": collision_count},
                )
            )
        energy_failures = int(plan.metrics.get("energy_infeasible_assignment_count", 0))
        if energy_failures:
            violations.append(
                HardViolation(
                    code="energy_infeasible",
                    message=f"Plan contains {energy_failures} assignments below battery reserve.",
                    evidence={"infeasible_assignment_count": energy_failures},
                )
            )
        severe_rule_count = int(plan.metrics.get("rule_critical_violation_count", 0))
        if severe_rule_count:
            violations.append(
                HardViolation(
                    code="severe_rule_violation",
                    message=f"Plan contains {severe_rule_count} critical rule violations.",
                    evidence={"critical_rule_violation_count": severe_rule_count},
                )
            )
        resource_conflicts = int(plan.metrics.get("charger_capacity_conflict_count", 0))
        if resource_conflicts:
            violations.append(
                HardViolation(
                    code="resource_conflict",
                    message=f"Plan contains {resource_conflicts} charger capacity conflicts.",
                    evidence={"charger_capacity_conflict_count": resource_conflicts},
                )
            )
        return HardConstraintResult(
            plan_id=plan.plan_id,
            feasible=not violations,
            hard_violations=tuple(violations),
            checked_constraints=self.checked_constraints,
        )

    def apply_result(self, plan: SchedulePlan, result: HardConstraintResult) -> SchedulePlan:
        """Attach feasibility evidence while preserving the SchedulePlan schema."""

        updated = deepcopy(plan)
        updated.metrics.update(
            {
                "hard_constraint_feasible": result.feasible,
                "hard_violation_count": len(result.hard_violations),
                "hard_violations": [asdict(item) for item in result.hard_violations],
                "hard_constraints_checked": list(result.checked_constraints),
            }
        )
        return updated
