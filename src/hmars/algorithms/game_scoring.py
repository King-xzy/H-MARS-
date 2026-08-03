"""Multi-objective game scoring for H-MARS schedule plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from statistics import pstdev
from typing import Any

from hmars.core.models import SchedulePlan


GAME_SCORING_EVIDENCE_SCHEMA_VERSION = "game_scoring_evidence_v2"


@dataclass(frozen=True)
class GameScoringConfig:
    """Weights for H-MARS multi-objective utility."""

    order_fulfillment_weight: float = 0.20
    deadline_satisfaction_weight: float = 0.15
    path_efficiency_weight: float = 0.12
    traffic_safety_weight: float = 0.15
    energy_safety_weight: float = 0.14
    charging_efficiency_weight: float = 0.08
    load_balance_weight: float = 0.08
    rule_compliance_weight: float = 0.08
    replan_risk_weight: float = 0.0
    violation_penalty_weight: float = 0.0


@dataclass(frozen=True)
class GameScoreBreakdown:
    """Detailed score evidence for one SchedulePlan."""

    plan_id: str
    strategy_name: str
    total_score: float
    order_fulfillment_score: float
    deadline_satisfaction_score: float
    path_efficiency_score: float
    traffic_safety_score: float
    energy_safety_score: float
    charging_efficiency_score: float
    load_balance_score: float
    rule_compliance_score: float
    replan_risk_penalty: float
    violation_penalty: float
    weighted_components: dict[str, float]
    objective_details: dict[str, dict[str, Any]]
    raw_metrics: dict[str, Any]
    explanation: str


class GameScoring:
    """Compute deterministic multi-objective utility for schedule plans."""

    def __init__(self, config: GameScoringConfig | None = None):
        """Create a game scorer."""

        self.config = config or GameScoringConfig()

    def score_plan(self, plan: SchedulePlan, context: dict[str, Any] | None = None) -> GameScoreBreakdown:
        """Score one SchedulePlan using normalized objectives and penalties."""

        context = context or {}
        task_evidence, authoritative_task_count = self._authoritative_task_evidence(
            plan,
            context.get("tasks", []),
        )
        order_raw = self._order_fulfillment_evidence(
            plan,
            task_evidence,
            authoritative_task_count,
        )
        deadline_raw = self._deadline_satisfaction_evidence(
            task_evidence,
            authoritative_task_count,
        )
        charging_raw = self._charging_efficiency_evidence(plan)
        balance_raw = self._load_balance_evidence(plan)
        path_raw = self._path_efficiency_evidence(plan)

        order_score = self._order_fulfillment_score(order_raw)
        deadline_score = self._deadline_satisfaction_score(deadline_raw)
        path_score = self._path_efficiency_score(plan, path_raw)
        traffic_score = self._traffic_safety_score(plan)
        energy_score = self._energy_safety_score(plan)
        charging_score = self._charging_efficiency_score(charging_raw)
        balance_score = self._load_balance_score(balance_raw)
        rule_score = self._rule_compliance_score(plan)
        replan_penalty = self._replan_risk_penalty(plan)
        violation_penalty = self._violation_penalty(plan)

        values = {
            "order_fulfillment": order_score,
            "deadline_satisfaction": deadline_score,
            "path_efficiency": path_score,
            "traffic_safety": traffic_score,
            "energy_safety": energy_score,
            "charging_efficiency": charging_score,
            "load_balance": balance_score,
            "rule_compliance": rule_score,
        }
        raw_weights = {
            "order_fulfillment": self.config.order_fulfillment_weight,
            "deadline_satisfaction": self.config.deadline_satisfaction_weight,
            "path_efficiency": self.config.path_efficiency_weight,
            "traffic_safety": self.config.traffic_safety_weight,
            "energy_safety": self.config.energy_safety_weight,
            "charging_efficiency": self.config.charging_efficiency_weight,
            "load_balance": self.config.load_balance_weight,
            "rule_compliance": self.config.rule_compliance_weight,
        }
        weight_total = sum(max(0.0, weight) for weight in raw_weights.values()) or 1.0
        normalized_weights = {name: max(0.0, weight) / weight_total for name, weight in raw_weights.items()}
        weighted = {
            name: values[name] * normalized_weights[name]
            for name in values
        }
        total = round(_clamp(sum(weighted.values())), 4)
        raw_values = {
            "order_fulfillment": order_raw,
            "deadline_satisfaction": deadline_raw,
            "path_efficiency": path_raw,
            "traffic_safety": self._raw_objective_value("traffic_safety", plan),
            "energy_safety": self._raw_objective_value("energy_safety", plan),
            "charging_efficiency": charging_raw,
            "load_balance": balance_raw,
            "rule_compliance": self._raw_objective_value("rule_compliance", plan),
        }
        objective_details = {
            name: {
                "raw_value": raw_values[name],
                "normalized_value": round(values[name], 4),
                "weight": round(normalized_weights[name], 4),
                "weighted_score": round(weighted[name], 4),
            }
            for name in values
        }
        explanation = self._build_explanation(
            plan,
            total,
            {
                "order": order_score,
                "deadline": deadline_score,
                "path": path_score,
                "traffic": traffic_score,
                "energy": energy_score,
                "charging": charging_score,
                "balance": balance_score,
                "rule": rule_score,
                "replan_penalty": replan_penalty,
                "violation_penalty": violation_penalty,
            },
        )
        return GameScoreBreakdown(
            plan_id=plan.plan_id,
            strategy_name=plan.strategy_name,
            total_score=total,
            order_fulfillment_score=order_score,
            deadline_satisfaction_score=deadline_score,
            path_efficiency_score=path_score,
            traffic_safety_score=traffic_score,
            energy_safety_score=energy_score,
            charging_efficiency_score=charging_score,
            load_balance_score=balance_score,
            rule_compliance_score=rule_score,
            replan_risk_penalty=replan_penalty,
            violation_penalty=violation_penalty,
            weighted_components={key: round(value, 4) for key, value in weighted.items()},
            objective_details=objective_details,
            raw_metrics=dict(plan.metrics),
            explanation=explanation,
        )

    def _raw_objective_value(
        self,
        name: str,
        plan: SchedulePlan,
    ) -> dict[str, Any]:
        """Return auditable, unnormalized evidence for one objective."""

        if name == "path_efficiency":
            return self._path_efficiency_evidence(plan)
        if name == "traffic_safety":
            return {
                "conflicts": _metric(plan, "traffic_conflict_count", 0),
                "deadlock_risks": _metric(plan, "deadlock_risk_count", 0),
                "severity": _metric(plan, "traffic_severity_score", 0),
            }
        if name == "energy_safety":
            terminal_infeasible = _terminal_egress_infeasible_count(plan)
            return {
                "infeasible_assignments": _metric(plan, "energy_infeasible_assignment_count", 0),
                "infeasible_terminal_egress": terminal_infeasible,
                "low_battery_robots": _metric(plan, "energy_low_battery_robot_count", 0),
                "critical_robots": _metric(plan, "energy_critical_robot_count", 0),
                "risk": _metric(plan, "energy_risk_score", 0),
            }
        return {
            "violations": _metric(plan, "rule_violation_count", 0),
            "critical_violations": _metric(plan, "rule_critical_violation_count", 0),
        }

    def apply_score_to_plan(self, plan: SchedulePlan, score: GameScoreBreakdown) -> SchedulePlan:
        """Return a copy of plan with game score metrics and explanation appended."""

        updated = deepcopy(plan)
        deadline_evidence = dict(
            score.objective_details.get("deadline_satisfaction", {}).get(
                "raw_value",
                {},
            )
        )
        canonical_score = self._canonical_score(score.objective_details)
        observed_weights = asdict(self.config)
        evaluation_weight_hash = _hash_json(observed_weights)
        evidence_schema = {
            "schema_version": GAME_SCORING_EVIDENCE_SCHEMA_VERSION,
            "objective_semantics_version": "authoritative_task_universe_v2",
            "objective_names": sorted(score.objective_details),
            "weight_fields": sorted(observed_weights),
            "canonical_score_source": "game_objective_details.normalized_value",
        }
        # Before this stage total_score is the allocator's unbounded utility.
        # After GameScoring it must represent the public, normalized plan score.
        updated.total_score = score.total_score
        updated.metrics.update(
            {
                "game_total_score": score.total_score,
                "canonical_score": canonical_score,
                "game_score_breakdown": asdict(score),
                "game_objective_details": score.objective_details,
                "game_scoring_weights": observed_weights,
                # These two hashes are persisted with the scored plan so a
                # research campaign can verify the *observed* evaluator.  The
                # runner must never substitute its preregistered expected hash
                # when this evidence is absent.
                "evaluation_weight_hash": evaluation_weight_hash,
                "game_scoring_evidence_schema_version": (
                    GAME_SCORING_EVIDENCE_SCHEMA_VERSION
                ),
                "game_scoring_evidence_schema_hash": _hash_json(evidence_schema),
                "final_score": score.total_score,
                "order_fulfillment_score": score.order_fulfillment_score,
                "deadline_satisfaction_score": score.deadline_satisfaction_score,
                # Explicit names distinguish the continuous planning utility
                # from the binary execution on-time rate.
                "deadline_utility": score.deadline_satisfaction_score,
                "planning_deadline_utility": score.deadline_satisfaction_score,
                "planning_on_time_rate": deadline_evidence.get(
                    "on_time_rate",
                    0.0,
                ),
                "planning_average_lateness_all_tasks": deadline_evidence.get(
                    "average_lateness_all_tasks",
                    0.0,
                ),
                "planning_average_lateness_late_tasks": deadline_evidence.get(
                    "average_lateness_late_tasks",
                    0.0,
                ),
                "path_efficiency_score": score.path_efficiency_score,
                "traffic_safety_score": score.traffic_safety_score,
                "energy_safety_score": score.energy_safety_score,
                "charging_efficiency_score": score.charging_efficiency_score,
                "load_balance_score": score.load_balance_score,
                "game_order_fulfillment_score": score.order_fulfillment_score,
                "game_deadline_satisfaction_score": score.deadline_satisfaction_score,
                "game_path_efficiency_score": score.path_efficiency_score,
                "game_traffic_safety_score": score.traffic_safety_score,
                "game_energy_safety_score": score.energy_safety_score,
                "game_charging_efficiency_score": score.charging_efficiency_score,
                "game_load_balance_score": score.load_balance_score,
                "game_rule_compliance_score": score.rule_compliance_score,
            }
        )
        updated.explanation = f"{updated.explanation} Game scoring: {score.explanation}".strip()
        return updated

    @staticmethod
    def _canonical_score(objective_details: dict[str, dict[str, Any]]) -> float:
        """Score objectives with the immutable baseline weights for fair round comparison."""

        baseline = GameScoringConfig()
        weights = {
            "order_fulfillment": baseline.order_fulfillment_weight,
            "deadline_satisfaction": baseline.deadline_satisfaction_weight,
            "path_efficiency": baseline.path_efficiency_weight,
            "traffic_safety": baseline.traffic_safety_weight,
            "energy_safety": baseline.energy_safety_weight,
            "charging_efficiency": baseline.charging_efficiency_weight,
            "load_balance": baseline.load_balance_weight,
            "rule_compliance": baseline.rule_compliance_weight,
        }
        total_weight = sum(weights.values()) or 1.0
        return round(
            _clamp(
                sum(
                    float(objective_details.get(name, {}).get("normalized_value", 0.0)) * weight
                    for name, weight in weights.items()
                )
                / total_weight
            ),
            4,
        )

    @staticmethod
    def _order_fulfillment_score(evidence: dict[str, Any]) -> float:
        """Score assignment and path coverage against the complete task universe."""

        total = int(evidence["total"])
        if total <= 0:
            return 0.0
        score = 0.65 * float(evidence["assignment_ratio"]) + 0.35 * float(
            evidence["path_coverage_ratio"]
        )
        return round(_clamp(score), 4)

    @staticmethod
    def _deadline_satisfaction_score(evidence: dict[str, Any]) -> float:
        """Score every task; missing assignment/timing/deadline evidence contributes zero."""

        total = int(evidence["total"])
        if total <= 0:
            return 0.0
        return round(_clamp(float(evidence["satisfaction_sum"]) / total), 4)

    def _path_efficiency_score(
        self,
        plan: SchedulePlan,
        evidence: dict[str, Any] | None = None,
    ) -> float:
        evidence = evidence or self._path_efficiency_evidence(plan)
        average_distance = float(evidence["average_distance"])
        average_time = float(evidence["average_execution_time"])
        distance_score = 1.0 / (1.0 + average_distance / 50.0)
        time_score = 1.0 / (1.0 + average_time / 50.0)
        return round(_clamp(0.65 * distance_score + 0.35 * time_score), 4)

    @staticmethod
    def _path_efficiency_evidence(plan: SchedulePlan) -> dict[str, Any]:
        """Recompute task plus typed terminal movement from executable paths."""

        assignments_by_task = {
            assignment.task_id: assignment for assignment in plan.assignments
        }
        path_assignments = [
            assignment
            for assignment in plan.assignments
            if assignment.path is not None and assignment.path.path
        ]
        if path_assignments:
            task_distance = sum(
                _movement_distance(assignment.path.path)
                for assignment in path_assignments
            )
            task_time = sum(
                max(
                    0,
                    int(assignment.path.path[-1].t)
                    - int(assignment.path.path[0].t),
                )
                for assignment in path_assignments
            )
        else:
            task_distance = _metric(
                plan,
                "total_task_path_distance",
                _metric(
                    plan,
                    "total_path_distance",
                    _metric(plan, "total_estimated_distance", 0),
                ),
            )
            task_time = 0.0

        terminal_distance = 0.0
        terminal_time = 0.0
        terminal_count = 0
        execution_end_times = [
            int(assignment.planned_end_time or 0)
            for assignment in plan.assignments
        ]
        for schedule in plan.robot_schedules:
            egress = schedule.terminal_egress
            if egress is None:
                continue
            terminal_count += 1
            assignment = assignments_by_task.get(egress.after_task_id)
            runtime_replanned = bool(
                isinstance(egress.provenance, dict)
                and egress.provenance.get("runtime_replanned")
            )
            origin = (
                assignment.path.path[-1].position
                if not runtime_replanned
                and assignment is not None
                and assignment.path is not None
                and assignment.path.path
                else None
            )
            terminal_distance += _movement_distance(
                egress.path.path,
                origin=origin,
            )
            egress_origin_time = (
                int(assignment.planned_end_time)
                if not runtime_replanned
                and assignment is not None
                and assignment.planned_end_time is not None
                else int(egress.planned_start_time) - 1
            )
            terminal_time += max(
                0,
                int(egress.planned_end_time)
                - egress_origin_time,
            )
            execution_end_times.append(int(egress.planned_end_time))

        total_distance = float(task_distance) + terminal_distance
        total_time = float(task_time) + terminal_time
        denominator = max(len(plan.assignments), 1)
        return {
            "task_distance": round(float(task_distance), 4),
            "terminal_egress_distance": round(terminal_distance, 4),
            "total_distance": round(total_distance, 4),
            "average_distance": round(total_distance / denominator, 4),
            "task_execution_time": round(float(task_time), 4),
            "terminal_egress_time": round(terminal_time, 4),
            "total_execution_time": round(total_time, 4),
            "average_execution_time": round(total_time / denominator, 4),
            "terminal_egress_count": terminal_count,
            "makespan": max(execution_end_times, default=0),
            "deadline_boundary": "task_assignment_planned_end_only",
            "path_boundary": "task_paths_plus_terminal_egress",
        }

    def _traffic_safety_score(self, plan: SchedulePlan) -> float:
        assignment_count = max(len(plan.assignments), 1)
        conflict_count = _metric(plan, "traffic_conflict_count", 0)
        severity = _metric(plan, "traffic_severity_score", 0)
        deadlock = _metric(plan, "deadlock_risk_count", 0)
        event_ratio = _clamp((conflict_count + deadlock) / assignment_count)
        severity_ratio = _clamp(severity / (assignment_count * 5.0))
        risk = 0.7 * event_ratio + 0.3 * severity_ratio
        return round(_clamp(1.0 - risk), 4)

    def _energy_safety_score(self, plan: SchedulePlan) -> float:
        assignment_count = max(len(plan.assignments), 1)
        risk = _metric(plan, "energy_risk_score", 0)
        infeasible = (
            _metric(plan, "energy_infeasible_assignment_count", 0)
            + _terminal_egress_infeasible_count(plan)
        )
        low = _metric(plan, "energy_low_battery_robot_count", 0)
        critical = _metric(plan, "energy_critical_robot_count", 0)
        risk_ratio = risk / max(risk + assignment_count, 1.0)
        event_ratio = _clamp((infeasible + low * 0.5 + critical * 0.75) / assignment_count)
        penalty = 0.65 * event_ratio + 0.35 * risk_ratio
        return round(_clamp(1.0 - penalty), 4)

    @staticmethod
    def _charging_efficiency_score(evidence: dict[str, Any]) -> float:
        """Score response coverage and resource use, not energy-risk magnitude itself."""

        demand = int(evidence["demand_count"])
        if demand <= 0:
            return 1.0
        response_coverage = float(evidence["response_coverage"])
        queue_ratio = float(evidence["queue_ratio"])
        overload_ratio = float(evidence["overload_ratio"])
        response_quality = _clamp(1.0 - 0.55 * queue_ratio - 0.25 * overload_ratio)
        score = response_coverage * response_quality
        return round(_clamp(score), 4)

    @staticmethod
    def _load_balance_score(evidence: dict[str, Any]) -> float:
        """Score task dispersion across every robot represented in the global plan."""

        assignment_count = int(evidence["assignment_count"])
        values = list(evidence["task_count_by_robot"].values())
        if assignment_count <= 0 or not values:
            return 0.0
        if len(values) == 1:
            return 0.7 if values[0] <= 1 else 0.5
        return round(_clamp(1.0 - pstdev(values) / max(max(values), 1)), 4)

    def _authoritative_task_evidence(
        self,
        plan: SchedulePlan,
        context_tasks: Any,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Build the union of context tasks, global records, and actual assignments."""

        evidence: dict[str, dict[str, Any]] = {}
        for task in context_tasks or []:
            task_id = str(_field(task, "task_id", "") or "")
            if not task_id:
                continue
            metadata = _field(task, "metadata", {}) or {}
            evidence[task_id] = {
                "task_id": task_id,
                "deadline": _optional_number(_field(task, "deadline")),
                "release_time": _optional_number(
                    _field(metadata, "release_time", _field(metadata, "created_time", 0))
                ),
                "planned_end_time": None,
                "assigned": False,
                "sources": ["context.tasks"],
            }

        for record in plan.task_records:
            task_id = str(record.task_id)
            item = evidence.setdefault(
                task_id,
                {
                    "task_id": task_id,
                    "deadline": None,
                    "release_time": 0.0,
                    "planned_end_time": None,
                    "assigned": False,
                    "sources": [],
                },
            )
            item["deadline"] = _optional_number(record.deadline)
            item["release_time"] = _optional_number(record.release_time) or 0.0
            item["planned_end_time"] = _optional_number(record.planned_end_time)
            item["sources"].append("plan.task_records")

        assigned_task_ids: set[str] = set()
        service_end_times = (
            plan.metrics.get("task_service_end_times", {})
            if isinstance(plan.metrics, dict)
            else {}
        )
        if not isinstance(service_end_times, dict):
            service_end_times = {}
        for assignment in plan.assignments:
            task_id = str(assignment.task_id)
            assigned_task_ids.add(task_id)
            item = evidence.setdefault(
                task_id,
                {
                    "task_id": task_id,
                    "deadline": None,
                    "release_time": 0.0,
                    "planned_end_time": None,
                    "assigned": False,
                    "sources": [],
                },
            )
            item["assigned"] = True
            service_end = service_end_times.get(assignment.task_id)
            if service_end is not None:
                item["planned_end_time"] = float(service_end)
                item["sources"].append("plan.metrics.task_service_end_times")
            elif assignment.planned_end_time is not None:
                item["planned_end_time"] = float(assignment.planned_end_time)
            item["sources"].append("plan.assignments")

        # A record may carry stale assigned/status fields after a structural edit.
        # Actual ScheduleAssignment membership is therefore the assignment authority.
        for task_id, item in evidence.items():
            item["assigned"] = task_id in assigned_task_ids
            item["sources"] = sorted(set(item["sources"]))

        reported_total = max(
            _nonnegative_int(_metric(plan, "global_task_count", 0)),
            _nonnegative_int(_metric(plan, "total_task_count", 0)),
            _nonnegative_int(_metric(plan, "planned_tasks", 0)),
            _nonnegative_int(_metric(plan, "assigned_task_count", len(assigned_task_ids)))
            + _nonnegative_int(_metric(plan, "unassigned_task_count", 0)),
        )
        authoritative_count = max(len(evidence), reported_total)
        return evidence, authoritative_count

    def _order_fulfillment_evidence(
        self,
        plan: SchedulePlan,
        task_evidence: dict[str, dict[str, Any]],
        total: int,
    ) -> dict[str, Any]:
        """Return coverage evidence with one common full-task denominator."""

        assigned_ids = {
            str(assignment.task_id)
            for assignment in plan.assignments
        }
        actual_path_ids = {
            str(assignment.task_id)
            for assignment in plan.assignments
            if assignment.path is not None
        }
        reported_path_planned = _nonnegative_int(
            _metric(plan, "path_planned_count", len(actual_path_ids))
        )
        # Legacy single-stage plans may only persist the path counter.  Once at
        # least one assignment embeds a path, the embedded objects are authoritative.
        path_planned = (
            len(actual_path_ids)
            if actual_path_ids
            else min(reported_path_planned, len(assigned_ids))
        )
        assigned = min(len(assigned_ids), total)
        path_planned = min(path_planned, assigned, total)
        denominator = max(total, 1)
        assignment_ratio = assigned / denominator
        path_ratio = path_planned / denominator
        return {
            "total": total,
            "known_task_records": len(task_evidence),
            "missing_task_details": max(0, total - len(task_evidence)),
            "assigned": assigned,
            "unassigned": max(0, total - assigned),
            "path_planned": path_planned,
            "path_failed_or_missing": max(0, total - path_planned),
            "assignment_ratio": round(_clamp(assignment_ratio), 6),
            "path_coverage_ratio": round(_clamp(path_ratio), 6),
            "reported_assigned": _nonnegative_int(
                _metric(plan, "assigned_task_count", len(assigned_ids))
            ),
            "reported_unassigned": _nonnegative_int(
                _metric(plan, "unassigned_task_count", max(0, total - assigned))
            ),
            "reported_path_planned": reported_path_planned,
            "reported_path_failed": _nonnegative_int(
                _metric(plan, "path_failed_count", max(0, total - path_planned))
            ),
            "score_formula": "0.65*assigned/total + 0.35*path_planned/total",
        }

    @staticmethod
    def _deadline_satisfaction_evidence(
        task_evidence: dict[str, dict[str, Any]],
        total: int,
    ) -> dict[str, Any]:
        """Return complete deadline evidence; omitted tasks remain explicit misses."""

        on_time = 0
        late = 0
        evaluated = 0
        total_lateness = 0.0
        max_lateness = 0.0
        satisfaction_sum = 0.0
        missing_task_ids: list[str] = []

        for task_id, item in sorted(task_evidence.items()):
            deadline = _optional_number(item.get("deadline"))
            end_time = _optional_number(item.get("planned_end_time"))
            assigned = bool(item.get("assigned"))
            if not assigned or deadline is None or end_time is None:
                missing_task_ids.append(task_id)
                continue
            evaluated += 1
            lateness = max(0.0, end_time - deadline)
            if lateness <= 0:
                on_time += 1
                satisfaction_sum += 1.0
                continue
            late += 1
            total_lateness += lateness
            max_lateness = max(max_lateness, lateness)
            release_time = _optional_number(item.get("release_time")) or 0.0
            available_slack = max(deadline - release_time, 1.0)
            satisfaction_sum += _clamp(1.0 - lateness / available_slack)

        unnamed_missing = max(0, total - len(task_evidence))
        missing = max(0, total - evaluated)
        on_time_rate = on_time / max(total, 1)
        deadline_utility = satisfaction_sum / max(total, 1)
        average_lateness_all_tasks = total_lateness / max(total, 1)
        average_lateness_late_tasks = total_lateness / max(late, 1)
        return {
            "total": total,
            "evaluated": evaluated,
            "on_time": on_time,
            "late": late,
            "missing": missing,
            "unnamed_missing_task_details": unnamed_missing,
            "missing_task_ids": missing_task_ids,
            "total_lateness": round(total_lateness, 4),
            # ``average_lateness`` is retained as the historical all-task
            # planning mean.  The explicit aliases prevent consumers from
            # comparing it with the legacy late-only simulation field.
            "average_lateness": round(total_lateness / max(evaluated, 1), 4),
            "average_lateness_all_tasks": round(
                average_lateness_all_tasks,
                4,
            ),
            "average_lateness_late_tasks": round(
                average_lateness_late_tasks,
                4,
            ),
            "max_lateness": round(max_lateness, 4),
            "satisfaction_sum": round(satisfaction_sum, 6),
            "on_time_rate": round(on_time_rate, 4),
            "deadline_utility": round(deadline_utility, 4),
            "score_denominator": total,
            "score_formula": (
                "sum(on_time=1, late=max(0,1-lateness/(deadline-release_time)), "
                "missing=0)/total"
            ),
        }

    @staticmethod
    def _load_balance_evidence(plan: SchedulePlan) -> dict[str, Any]:
        """Include zero-task robot schedules in the dispersion calculation."""

        eligible_schedules = [
            schedule
            for schedule in plan.robot_schedules
            if not str(schedule.status).startswith("ineligible_")
        ]
        robot_ids = {
            str(schedule.robot_id)
            for schedule in eligible_schedules
        }
        robot_ids.update(str(assignment.robot_id) for assignment in plan.assignments)
        counts = {robot_id: 0 for robot_id in sorted(robot_ids)}
        for assignment in plan.assignments:
            robot_id = str(assignment.robot_id)
            counts[robot_id] = counts.get(robot_id, 0) + 1
        values = list(counts.values())
        return {
            "task_count_by_robot": counts,
            "eligible_robot_count": len(counts),
            "excluded_ineligible_robot_ids": sorted(
                str(schedule.robot_id)
                for schedule in plan.robot_schedules
                if str(schedule.status).startswith("ineligible_")
            ),
            "used_robot_count": sum(value > 0 for value in values),
            "idle_robot_count": sum(value == 0 for value in values),
            "assignment_count": len(plan.assignments),
            "population_stddev": round(pstdev(values), 6) if values else 0.0,
            "maximum_task_count": max(values, default=0),
            "score_formula": "1-pstdev(all_robot_task_counts)/max(all_robot_task_counts)",
        }

    @staticmethod
    def _charging_efficiency_evidence(plan: SchedulePlan) -> dict[str, Any]:
        """Separate charging response quality from the energy-risk objective."""

        decisions = _nonnegative_int(_metric(plan, "charging_decision_count", 0))
        queue = _nonnegative_int(_metric(plan, "queue_for_charging_count", 0))
        opportunity = _nonnegative_int(_metric(plan, "opportunity_charge_count", 0))
        charge_now = _nonnegative_int(_metric(plan, "charge_now_count", 0))
        available = _nonnegative_int(_metric(plan, "charger_available_count", 0))
        low = _nonnegative_int(_metric(plan, "energy_low_battery_robot_count", 0))
        critical = _nonnegative_int(_metric(plan, "energy_critical_robot_count", 0))
        infeasible = _nonnegative_int(
            _metric(plan, "energy_infeasible_assignment_count", 0)
        )
        explicit_demand = max(
            _nonnegative_int(_metric(plan, "charging_demand_count", 0)),
            _nonnegative_int(_metric(plan, "charging_required_robot_count", 0)),
        )
        explicit_unserved = _nonnegative_int(
            _metric(plan, "unserved_charging_request_count", 0)
        )

        rows = [
            item
            for item in plan.metrics.get("charging_decisions", [])
            if isinstance(item, dict)
        ]
        risk_robot_ids = {
            str(item.get("robot_id"))
            for item in plan.metrics.get("energy_robot_details", [])
            if isinstance(item, dict)
            and item.get("robot_id")
            and (
                str(item.get("risk_level", "")).lower()
                in {"low_battery", "critical", "infeasible"}
                or item.get("feasible") is False
            )
        }
        if rows:
            charge_now = sum(str(item.get("action")) == "charge_now" for item in rows)
            queue = sum(
                str(item.get("action")) == "queue_for_charging" for item in rows
            )
            opportunity = sum(
                str(item.get("action")) == "opportunity_charge" for item in rows
            )
            unavailable = sum(
                str(item.get("action")) == "charger_unavailable" for item in rows
            )
            decisions = len(rows)
        else:
            unavailable = max(
                0,
                decisions - charge_now - queue - opportunity,
            )

        demand = max(
            explicit_demand,
            len(risk_robot_ids),
            low,
            critical,
            infeasible,
            explicit_unserved,
        )
        actionable_responses = min(demand, charge_now + queue)
        unserved = max(
            demand - actionable_responses,
            explicit_unserved,
        )
        response_coverage = (
            actionable_responses / demand
            if demand > 0
            else 1.0
        )
        queue_ratio = queue / max(actionable_responses, 1)
        overload_ratio = max(0, charge_now - available) / max(charge_now, 1)
        return {
            "demand_count": demand,
            "demand_sources": {
                "explicit": explicit_demand,
                "explicit_unserved_requests": explicit_unserved,
                "risk_robot_ids": sorted(risk_robot_ids),
                "low_battery_robots": low,
                "critical_robots": critical,
                "infeasible_assignments": infeasible,
            },
            "decisions": decisions,
            "charge_now": charge_now,
            "queued": queue,
            "opportunity": opportunity,
            "unavailable_decisions": unavailable,
            "available_chargers": available,
            "actionable_responses": actionable_responses,
            "unserved_demand": unserved,
            "response_coverage": round(_clamp(response_coverage), 6),
            "queue_ratio": round(_clamp(queue_ratio), 6),
            "overload_ratio": round(_clamp(overload_ratio), 6),
            "score_formula": (
                "if demand=0: 1; else response_coverage * "
                "max(0,1-0.55*queue_ratio-0.25*overload_ratio)"
            ),
            "semantic_boundary": (
                "charging_efficiency measures response coverage and charger use; "
                "energy_safety separately measures feasibility and risk magnitude"
            ),
        }

    def _rule_compliance_score(self, plan: SchedulePlan) -> float:
        if "rule_compliance_score" in plan.metrics:
            return round(_clamp(_metric(plan, "rule_compliance_score", 1.0)), 4)
        return round(_clamp(1.0 - len(plan.violations) * 0.03), 4)

    def _replan_risk_penalty(self, plan: SchedulePlan) -> float:
        next_step = str(plan.metrics.get("recommended_next_step", "accept_plan"))
        penalty = 0.0
        if next_step == "replan_required":
            penalty += 0.8
        elif next_step == "manual_review":
            penalty += 0.45
        elif next_step == "accept_with_wait_actions":
            penalty += 0.2
        if bool(plan.metrics.get("has_critical_conflict", False)):
            penalty += 0.25
        if (
            _metric(plan, "energy_infeasible_assignment_count", 0)
            + _terminal_egress_infeasible_count(plan)
            > 0
        ):
            penalty += 0.25
        return round(_clamp(penalty), 4)

    def _violation_penalty(self, plan: SchedulePlan) -> float:
        rule_count = _metric(plan, "rule_violation_count", 0)
        critical_count = _metric(plan, "rule_critical_violation_count", 0)
        penalty = len(plan.violations) * 0.04 + rule_count * 0.03 + critical_count * 0.12
        return round(_clamp(penalty), 4)

    def _build_explanation(self, plan: SchedulePlan, total: float, values: dict[str, float]) -> str:
        strengths = sorted(
            [(name, value) for name, value in values.items() if "penalty" not in name],
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        weaknesses = sorted(
            [(name, value) for name, value in values.items() if "penalty" not in name],
            key=lambda item: item[1],
        )[:3]
        return (
            f"Plan {plan.plan_id} scored {total:.4f}. "
            f"Strengths: {', '.join(f'{name}={value:.2f}' for name, value in strengths)}. "
            f"Weaknesses: {', '.join(f'{name}={value:.2f}' for name, value in weaknesses)}. "
            f"Penalties: replan={values['replan_penalty']:.2f}, violations={values['violation_penalty']:.2f}."
        )


def _movement_distance(steps: list[Any], *, origin: Any | None = None) -> float:
    """Recompute movement edges, including an external shared origin."""

    positions = [step.position for step in steps]
    if origin is not None:
        positions.insert(0, origin)
    return float(
        sum(
            abs(int(current.x) - int(previous.x))
            + abs(int(current.y) - int(previous.y))
            for previous, current in zip(positions, positions[1:])
        )
    )


def _terminal_egress_infeasible_count(plan: SchedulePlan) -> float:
    """Read recomputed typed-segment failures from persisted energy evidence."""

    observed = sum(
        1
        for detail in plan.metrics.get("energy_robot_details", [])
        if isinstance(detail, dict)
        and detail.get("segment_type") == "terminal_egress"
        and detail.get("feasible") is False
    )
    return float(
        max(
            observed,
            _nonnegative_int(
                plan.metrics.get(
                    "energy_infeasible_terminal_egress_count",
                    0,
                )
            ),
        )
    )


def _metric(plan: SchedulePlan, name: str, default: float) -> float:
    value = plan.metrics.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read one field from either a Pydantic model or a mapping."""

    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _optional_number(value: Any) -> float | None:
    """Return a finite numeric evidence value, or None when it is absent."""

    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result in {float("inf"), float("-inf")}:
        return None
    return result


def _nonnegative_int(value: Any) -> int:
    """Normalize a count for evidence reporting without allowing negatives."""

    number = _optional_number(value)
    if number is None:
        return 0
    return max(0, int(number))


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _hash_json(value: Any) -> str:
    """Return the same canonical SHA-256 representation used by campaigns."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(payload).hexdigest()
