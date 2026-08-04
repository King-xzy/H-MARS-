"""Deterministic structural actions grounded on the Judge-selected plan.

This module does not apply actions and does not alter scoring.  It converts an
observed specialist opinion into at most one deadline action and at most one
load-balancing action whose references are taken from the selected candidate.
Every proposed action is accompanied by reproducible before/after evidence;
when no action can be justified, the result records why it failed closed.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any, Iterable

from pydantic import BaseModel, Field

from hmars.algorithms.allocation_scoring import score_robot_task_assignment
from hmars.agents.candidate_evaluation import (
    candidate_evaluation_integrity,
)
from hmars.core.enums import AgentRole
from hmars.core.models import Robot, ScheduleAssignment, SchedulePlan, Task
from hmars.orchestration.optimization_action import (
    OptimizationAction,
    OptimizationActionType,
    OptimizationActionValidator,
)


class CandidateBoundActionResult(BaseModel):
    """Artifact-safe output of candidate-bound action construction."""

    target_plan_id: str
    actions: list[OptimizationAction] = Field(default_factory=list)
    diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    rejections: list[dict[str, Any]] = Field(default_factory=list)


class CandidateBoundActionBuilder:
    """Build specialist actions from the Judge-selected candidate only."""

    BUILDER_VERSION = "candidate_bound_action_builder_v3"
    DEADLINE_RISK_THRESHOLD = 0.80
    LOAD_RISK_THRESHOLD = 0.75
    LOAD_SELECTED_GAP_EPSILON = 0.02

    _ROLE_BY_AGENT = {
        "OrderPriorityAgent": AgentRole.ORDER_PRIORITY.value,
        "RobotResourceAgent": AgentRole.ROBOT_RESOURCE.value,
    }

    def __init__(self, validator: OptimizationActionValidator | None = None):
        self.validator = validator or OptimizationActionValidator()

    def build(
        self,
        judge_plan: SchedulePlan | dict[str, Any],
        tasks: Iterable[Task | dict[str, Any]],
        robots: Iterable[Robot | dict[str, Any]],
        opinions: Iterable[Any],
        enabled_roles: Iterable[str | AgentRole] | None = None,
        *,
        current_time: int = 0,
        low_battery_threshold: float = 30.0,
        reserved_action_task_ids: Iterable[str] = (),
    ) -> CandidateBoundActionResult:
        """Return validated proposals and explicit fail-closed diagnostics.

        ``enabled_roles=None`` means that role filtering is not requested.
        Passing an empty iterable disables both specialist action builders.
        """

        plan = _coerce_plan(judge_plan)
        task_list = [_coerce_task(item) for item in tasks]
        robot_list = [_coerce_robot(item) for item in robots]
        normalized_opinions = [_coerce_mapping(item) for item in opinions]
        enabled = _normalize_enabled_roles(enabled_roles)
        plan_payload = plan.model_dump(mode="json")
        context = {
            "tasks": task_list,
            "robots": robot_list,
            "current_time": int(current_time),
            "low_battery_threshold": float(low_battery_threshold),
            "builder_input_hash": _stable_hash(
                {
                    "plan": plan_payload,
                    "tasks": [item.model_dump(mode="json") for item in task_list],
                    "robots": [
                        item.model_dump(mode="json") for item in robot_list
                    ],
                }
            ),
        }
        result = CandidateBoundActionResult(target_plan_id=plan.plan_id)
        reserved_task_ids = {
            str(item) for item in reserved_action_task_ids if str(item)
        }

        for agent_name, factory in (
            ("OrderPriorityAgent", self._build_deadline_action),
            ("RobotResourceAgent", self._build_load_action),
        ):
            role = self._ROLE_BY_AGENT[agent_name]
            if enabled is not None and role not in enabled and agent_name not in enabled:
                result.diagnostics.append(
                    {
                        "agent": agent_name,
                        "status": "skipped",
                        "reason": "agent_role_disabled",
                        "target_plan_id": plan.plan_id,
                    }
                )
                continue
            opinion = _source_opinion(normalized_opinions, agent_name)
            if opinion is None:
                result.diagnostics.append(
                    {
                        "agent": agent_name,
                        "status": "skipped",
                        "reason": "source_opinion_missing",
                        "target_plan_id": plan.plan_id,
                    }
                )
                continue
            expected_objective = (
                "deadline"
                if agent_name == "OrderPriorityAgent"
                else "load_balance"
            )
            current_integrity = candidate_evaluation_integrity(
                plan_payload,
                expected_objective,
                tasks=task_list,
            )
            evidence_gate = _specialist_evidence_gate(
                opinion,
                agent_name=agent_name,
                target_plan_id=plan.plan_id,
                target_integrity=current_integrity,
                deadline_risk_threshold=self.DEADLINE_RISK_THRESHOLD,
                load_risk_threshold=self.LOAD_RISK_THRESHOLD,
                load_selected_gap_epsilon=self.LOAD_SELECTED_GAP_EPSILON,
            )
            if not evidence_gate["eligible"]:
                result.diagnostics.append(
                    {
                        "agent": agent_name,
                        "status": "skipped",
                        "reason": evidence_gate["reason"],
                        "target_plan_id": plan.plan_id,
                        "risk_predicate": evidence_gate,
                    }
                )
                continue
            action, diagnostic, rejected = factory(
                plan,
                task_list,
                robot_list,
                opinion,
                {
                    **context,
                    "target_plan_fingerprint": current_integrity[
                        "candidate_fingerprint"
                    ],
                    "reserved_action_task_ids": sorted(reserved_task_ids),
                    "source_candidate_evaluation": evidence_gate[
                        "candidate_evaluation"
                    ],
                    "risk_predicate": {
                        key: value
                        for key, value in evidence_gate.items()
                        if key != "candidate_evaluation"
                    },
                    "builder_version": self.BUILDER_VERSION,
                    "builder_config": {
                        "deadline_risk_threshold": self.DEADLINE_RISK_THRESHOLD,
                        "load_risk_threshold": self.LOAD_RISK_THRESHOLD,
                        "load_selected_gap_epsilon": (
                            self.LOAD_SELECTED_GAP_EPSILON
                        ),
                    },
                },
            )
            result.diagnostics.append(diagnostic)
            result.rejections.extend(rejected)
            if action is not None:
                result.actions.append(action)
                reserved_task_ids.update(
                    str(task_id)
                    for task_id in (action.task_id, action.other_task_id)
                    if task_id
                )
        return result

    def _build_deadline_action(
        self,
        plan: SchedulePlan,
        tasks: list[Task],
        robots: list[Robot],
        opinion: dict[str, Any],
        context: dict[str, Any],
    ) -> tuple[OptimizationAction | None, dict[str, Any], list[dict[str, Any]]]:
        del robots
        tasks_by_id = {item.task_id: item for item in tasks}
        releases = _release_times(plan, tasks_by_id)
        before = _deadline_metrics(
            plan.assignments,
            tasks_by_id,
            release_times=releases,
        )
        candidates: list[
            tuple[tuple[int, int, int, float], tuple[str, str, str], dict[str, Any]]
        ] = []
        rejections: list[dict[str, Any]] = []
        reserved_task_ids = {
            str(item) for item in context.get("reserved_action_task_ids", [])
        }

        by_robot: dict[str, list[ScheduleAssignment]] = {}
        for assignment in plan.assignments:
            by_robot.setdefault(assignment.robot_id, []).append(assignment)
        for robot_id in sorted(by_robot):
            sequence = sorted(by_robot[robot_id], key=_assignment_order_key)
            for first, second in zip(sequence, sequence[1:]):
                pair_key = {
                    "agent": "OrderPriorityAgent",
                    "target_plan_id": plan.plan_id,
                    "robot_id": robot_id,
                    "task_id": first.task_id,
                    "other_task_id": second.task_id,
                }
                if {first.task_id, second.task_id} & reserved_task_ids:
                    rejections.append(
                        {
                            **pair_key,
                            "reason": "task_reserved_by_existing_structural_action",
                        }
                    )
                    continue
                first_task = tasks_by_id.get(first.task_id)
                second_task = tasks_by_id.get(second.task_id)
                timing = _swap_timing(first, second)
                if first_task is None or second_task is None:
                    rejections.append({**pair_key, "reason": "task_evidence_missing"})
                    continue
                if timing is None:
                    rejections.append({**pair_key, "reason": "planned_timing_invalid"})
                    continue
                if timing["new_second_start"] < releases.get(second.task_id, 0):
                    rejections.append(
                        {
                            **pair_key,
                            "reason": "release_time_violation",
                            "release_time": releases.get(second.task_id, 0),
                            "proposed_start_time": timing["new_second_start"],
                        }
                    )
                    continue
                after = _deadline_metrics(
                    plan.assignments,
                    tasks_by_id,
                    release_times=releases,
                    end_overrides={
                        second.task_id: timing["new_second_end"],
                        first.task_id: timing["new_first_end"],
                    },
                )
                before_key = _deadline_key(before)
                after_key = _deadline_key(after)
                if (
                    after_key >= before_key
                    or float(after["screening_deadline_satisfaction"])
                    <= float(before["screening_deadline_satisfaction"])
                ):
                    rejections.append(
                        {
                            **pair_key,
                            "reason": "deadline_objective_not_strictly_improved",
                            "objective_before": before,
                            "objective_after": after,
                        }
                    )
                    continue
                action = OptimizationAction(
                    agent="OrderPriorityAgent",
                    action_type=OptimizationActionType.SWAP_TASK_ORDER,
                    target_plan_id=plan.plan_id,
                    task_id=first.task_id,
                    other_task_id=second.task_id,
                    robot_id=robot_id,
                    reason=(
                        "Advance the adjacent task whose deadline evidence strictly "
                        "improves the lexicographic lateness objective."
                    ),
                    evidence={
                        **_opinion_provenance(
                            opinion,
                            agent_name="OrderPriorityAgent",
                            agent_role=AgentRole.ORDER_PRIORITY.value,
                            target_plan_id=plan.plan_id,
                            target_plan_fingerprint=context[
                                "target_plan_fingerprint"
                            ],
                            source_candidate_evaluation=context[
                                "source_candidate_evaluation"
                            ],
                            risk_predicate=context["risk_predicate"],
                            builder_version=context["builder_version"],
                            builder_config=context["builder_config"],
                            builder_input_hash=context["builder_input_hash"],
                            action_screening_input={
                                "plan_id": plan.plan_id,
                                "tasks": [
                                    tasks_by_id[first.task_id].model_dump(mode="json"),
                                    tasks_by_id[second.task_id].model_dump(mode="json"),
                                ],
                            },
                        ),
                        "evidence_source": "judge_selected_plan_assignments_and_tasks",
                        "judge_selected_plan_id": plan.plan_id,
                        "screening_proxy_only": True,
                        "final_validation_required": (
                            "MRTA_MAPF_Traffic_Charging_RuleRAG_HardConstraint_"
                            "GameScoring"
                        ),
                        "objective_order": [
                            "late_count",
                            "total_lateness",
                            "max_lateness",
                        ],
                        "objective_before": before,
                        "objective_after": after,
                        "timing_model": timing,
                        "deadlines": {
                            first.task_id: first_task.deadline,
                            second.task_id: second_task.deadline,
                        },
                    },
                    confidence=_bounded_confidence(opinion),
                    expected_effect=(
                        "Reduce the deterministic deadline objective before full "
                        "MRTA/MAPF regeneration and canonical rescoring."
                    ),
                )
                decision = self.validator.validate(action, plan, context)
                if not decision.accepted:
                    rejections.append(
                        {**pair_key, "reason": f"validator_rejected:{decision.reason}"}
                    )
                    continue
                action.evidence["validator"] = {
                    "accepted": True,
                    "reason": decision.reason,
                }
                payload = {
                    "action": action,
                    "objective_before": before,
                    "objective_after": after,
                }
                candidates.append(
                    (
                        (*after_key, -float(after["screening_deadline_satisfaction"])),
                        (robot_id, first.task_id, second.task_id),
                        payload,
                    )
                )

        if not candidates:
            return (
                None,
                {
                    "agent": "OrderPriorityAgent",
                    "status": "no_action",
                    "reason": "no_valid_strict_deadline_improvement",
                    "target_plan_id": plan.plan_id,
                    "objective_before": before,
                    "evaluated_adjacent_pairs": len(rejections),
                },
                rejections,
            )
        _, _, selected = min(candidates, key=lambda item: (item[0], item[1]))
        action = selected["action"]
        return (
            action,
            {
                "agent": "OrderPriorityAgent",
                "status": "proposed",
                "reason": "strict_deadline_improvement",
                "target_plan_id": plan.plan_id,
                "task_ids": [action.task_id, action.other_task_id],
                "objective_before": selected["objective_before"],
                "objective_after": selected["objective_after"],
                "alternative_improving_pair_count": len(candidates),
            },
            rejections,
        )

    def _build_load_action(
        self,
        plan: SchedulePlan,
        tasks: list[Task],
        robots: list[Robot],
        opinion: dict[str, Any],
        context: dict[str, Any],
    ) -> tuple[OptimizationAction | None, dict[str, Any], list[dict[str, Any]]]:
        tasks_by_id = {item.task_id: item for item in tasks}
        robots_by_id = {item.robot_id: item for item in robots}
        reserved_task_ids = {
            str(item) for item in context.get("reserved_action_task_ids", [])
        }
        eligible_schedule_ids = {
            str(item.robot_id)
            for item in plan.robot_schedules
            if not str(item.status).startswith("ineligible_")
        }
        assigned_robot_ids = {
            str(item.robot_id) for item in plan.assignments
        }
        robot_ids = sorted(
            (eligible_schedule_ids | assigned_robot_ids)
            if plan.robot_schedules
            else {item.robot_id for item in robots}
        )
        counts = Counter({robot_id: 0 for robot_id in robot_ids})
        counts.update(item.robot_id for item in plan.assignments)
        before = _load_metrics(counts, robot_ids)
        rejections: list[dict[str, Any]] = []
        if not robot_ids or before["load_range"] <= 0:
            return (
                None,
                {
                    "agent": "RobotResourceAgent",
                    "status": "no_action",
                    "reason": "load_already_balanced_or_no_robots",
                    "target_plan_id": plan.plan_id,
                    "objective_before": before,
                },
                rejections,
            )

        max_load = before["max_load"]
        min_load = before["min_load"]
        source_ids = sorted(robot_id for robot_id in robot_ids if counts[robot_id] == max_load)
        target_ids = sorted(robot_id for robot_id in robot_ids if counts[robot_id] == min_load)
        candidates: list[
            tuple[
                tuple[int, int, float, float, int, float],
                tuple[str, str, str],
                dict[str, Any],
            ]
        ] = []
        assignments_by_source = {
            source: sorted(
                (item for item in plan.assignments if item.robot_id == source),
                key=lambda item: item.task_id,
            )
            for source in source_ids
        }
        for source_id in source_ids:
            for target_id in target_ids:
                if source_id == target_id:
                    continue
                for assignment in assignments_by_source[source_id]:
                    task = tasks_by_id.get(assignment.task_id)
                    base = {
                        "agent": "RobotResourceAgent",
                        "target_plan_id": plan.plan_id,
                        "task_id": assignment.task_id,
                        "from_robot_id": source_id,
                        "to_robot_id": target_id,
                    }
                    if source_id not in robots_by_id:
                        rejections.append(
                            {
                                **base,
                                "reason": "source_robot_evidence_missing",
                            }
                        )
                        continue
                    target_robot = robots_by_id.get(target_id)
                    if target_robot is None:
                        rejections.append(
                            {
                                **base,
                                "reason": "target_robot_evidence_missing",
                            }
                        )
                        continue
                    if task is None:
                        rejections.append({**base, "reason": "task_evidence_missing"})
                        continue
                    if assignment.task_id in reserved_task_ids:
                        rejections.append(
                            {
                                **base,
                                "reason": "task_reserved_by_prior_candidate_bound_action",
                            }
                        )
                        continue
                    action = OptimizationAction(
                        agent="RobotResourceAgent",
                        action_type=OptimizationActionType.REASSIGN_TASK,
                        target_plan_id=plan.plan_id,
                        task_id=assignment.task_id,
                        from_robot_id=source_id,
                        to_robot_id=target_id,
                        reason=(
                            "Move one task from a maximum-load robot to a minimum-load "
                            "robot after deterministic feasibility validation."
                        ),
                        evidence={
                            **_opinion_provenance(
                                opinion,
                                agent_name="RobotResourceAgent",
                                agent_role=AgentRole.ROBOT_RESOURCE.value,
                                target_plan_id=plan.plan_id,
                                target_plan_fingerprint=context[
                                    "target_plan_fingerprint"
                                ],
                                source_candidate_evaluation=context[
                                    "source_candidate_evaluation"
                                ],
                                risk_predicate=context["risk_predicate"],
                                builder_version=context["builder_version"],
                                builder_config=context["builder_config"],
                                builder_input_hash=context[
                                    "builder_input_hash"
                                ],
                                action_screening_input={
                                    "plan_id": plan.plan_id,
                                    "assignment": assignment.model_dump(mode="json"),
                                    "task": task.model_dump(mode="json"),
                                    "source_robot_id": source_id,
                                    "target_robot": target_robot.model_dump(
                                        mode="json"
                                    ),
                                },
                            ),
                            "evidence_source": "judge_selected_plan_assignments_tasks_and_robots",
                            "judge_selected_plan_id": plan.plan_id,
                            "screening_proxy_only": True,
                            "final_validation_required": (
                                "MRTA_MAPF_Traffic_Charging_RuleRAG_"
                                "HardConstraint_GameScoring"
                            ),
                            "objective_order": [
                                "max_load",
                                "load_range",
                                "load_variance",
                                "load_balance_score",
                            ],
                            "objective_before": before,
                            "source_load": counts[source_id],
                            "target_load": counts[target_id],
                        },
                        confidence=_bounded_confidence(opinion),
                        expected_effect=(
                            "Reduce the deterministic load objective before full "
                            "MRTA/MAPF regeneration and canonical rescoring."
                        ),
                    )
                    decision = self.validator.validate(action, plan, context)
                    if not decision.accepted:
                        rejections.append(
                            {**base, "reason": f"validator_rejected:{decision.reason}"}
                        )
                        continue
                    target_score = score_robot_task_assignment(
                        target_robot,
                        task,
                        int(context.get("current_time", 0) or 0),
                        {
                            "low_battery_threshold": float(
                                context.get("low_battery_threshold", 30.0)
                            )
                        },
                    )
                    action.evidence["validator"] = {
                        "accepted": True,
                        "reason": decision.reason,
                    }
                    action.evidence["target_assignment_screening"] = {
                        "feasible": target_score.feasible,
                        "score": target_score.score,
                        "reason": target_score.reason,
                        "components": target_score.components,
                    }
                    after_counts = Counter(counts)
                    after_counts[source_id] -= 1
                    after_counts[target_id] += 1
                    after = _load_metrics(after_counts, robot_ids)
                    before_key = _load_key(before)
                    after_key = _load_key(after)
                    if (
                        after_key >= before_key
                        or float(after["load_balance_score"])
                        <= float(before["load_balance_score"])
                    ):
                        rejections.append(
                            {
                                **base,
                                "reason": "load_objective_not_strictly_improved",
                                "objective_before": before,
                                "objective_after": after,
                            }
                        )
                        continue
                    action.evidence["objective_after"] = after
                    current_lateness = max(
                        0,
                        int(assignment.planned_end_time or 0)
                        - int(task.deadline),
                    )
                    estimated_distance = float(
                        target_score.components.get("estimated_distance", 0.0)
                        or 0.0
                    )
                    candidates.append(
                        (
                            (
                                *after_key,
                                -float(target_score.score),
                                current_lateness,
                                estimated_distance,
                            ),
                            (source_id, target_id, assignment.task_id),
                            {"action": action, "objective_after": after},
                        )
                    )

        if not candidates:
            return (
                None,
                {
                    "agent": "RobotResourceAgent",
                    "status": "no_action",
                    "reason": "no_feasible_strict_load_improvement",
                    "target_plan_id": plan.plan_id,
                    "objective_before": before,
                    "evaluated_reassignments": len(rejections),
                },
                rejections,
            )
        _, _, selected = min(candidates, key=lambda item: (item[0], item[1]))
        action = selected["action"]
        return (
            action,
            {
                "agent": "RobotResourceAgent",
                "status": "proposed",
                "reason": "strict_load_improvement",
                "target_plan_id": plan.plan_id,
                "task_id": action.task_id,
                "from_robot_id": action.from_robot_id,
                "to_robot_id": action.to_robot_id,
                "objective_before": before,
                "objective_after": selected["objective_after"],
                "alternative_feasible_move_count": len(candidates),
            },
            rejections,
        )


def build_candidate_bound_actions(
    judge_plan: SchedulePlan | dict[str, Any],
    tasks: Iterable[Task | dict[str, Any]],
    robots: Iterable[Robot | dict[str, Any]],
    opinions: Iterable[Any],
    enabled_roles: Iterable[str | AgentRole] | None = None,
    **kwargs: Any,
) -> CandidateBoundActionResult:
    """Functional facade used by the optimization coordinator integration."""

    return CandidateBoundActionBuilder().build(
        judge_plan,
        tasks,
        robots,
        opinions,
        enabled_roles,
        **kwargs,
    )


def _coerce_plan(value: SchedulePlan | dict[str, Any]) -> SchedulePlan:
    return value if isinstance(value, SchedulePlan) else SchedulePlan(**value)


def _coerce_task(value: Task | dict[str, Any]) -> Task:
    return value if isinstance(value, Task) else Task(**value)


def _coerce_robot(value: Robot | dict[str, Any]) -> Robot:
    return value if isinstance(value, Robot) else Robot(**value)


def _coerce_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {}


def _normalize_enabled_roles(
    values: Iterable[str | AgentRole] | None,
) -> set[str] | None:
    if values is None:
        return None
    normalized: set[str] = set()
    for value in values:
        raw = value.value if isinstance(value, AgentRole) else str(value)
        normalized.add(raw)
    return normalized


def _source_opinion(
    opinions: list[dict[str, Any]], agent_name: str
) -> dict[str, Any] | None:
    matching = [item for item in opinions if str(item.get("agent_name") or "") == agent_name]
    if not matching:
        return None
    return min(
        matching,
        key=lambda item: (
            int(item.get("round_id", 0) or 0),
            str(item.get("opinion_id") or ""),
        ),
    )


def _opinion_provenance(
    opinion: dict[str, Any],
    *,
    agent_name: str,
    agent_role: str,
    target_plan_id: str,
    target_plan_fingerprint: str,
    source_candidate_evaluation: dict[str, Any],
    risk_predicate: dict[str, Any],
    builder_version: str,
    builder_config: dict[str, Any],
    builder_input_hash: str,
    action_screening_input: dict[str, Any],
) -> dict[str, Any]:
    metadata = opinion.get("metadata") if isinstance(opinion.get("metadata"), dict) else {}
    source_opinion_id = opinion.get("opinion_id")
    source_evaluation = source_candidate_evaluation
    debate_provenance = {
        "source_agent_name": agent_name,
        "source_agent_role": agent_role,
        "source_opinion_id": source_opinion_id,
        "materialization_stage": "post_judge_candidate_bound_action_builder",
    }
    return {
        "source_opinion_id": source_opinion_id,
        "source_round_id": int(opinion.get("round_id", 0) or 0),
        "source_selected_plan_id": (
            metadata.get("selected_plan_id") or opinion.get("plan_id")
        ),
        "source_position": opinion.get("position"),
        "source_candidate_evaluation": source_evaluation,
        "debate_provenance": debate_provenance,
        "regrounded_to_judge_candidate": True,
        "judge_candidate_fingerprint": target_plan_fingerprint,
        "proposal_origin": "post_judge_candidate_bound_builder",
        "authorship": "deterministic_materialization_from_agent_evaluation",
        "llm_authored": False,
        "triggered_by_agent_evidence": True,
        "source_agent_llm_source": metadata.get("llm_source") or "unknown",
        "causal_claim_scope": (
            "agent_evidence_triggered_deterministic_search_requires_"
            "full_pipeline_validation"
        ),
        "risk_predicate": risk_predicate,
        "source_opinion_hash": _stable_opinion_semantic_hash(opinion),
        "source_opinion_hash_schema_version": (
            "agent_opinion_semantics_v1"
        ),
        "source_candidate_evaluation_hash": _stable_hash(source_evaluation),
        "builder_version": builder_version,
        "builder_config": builder_config,
        "builder_input_hash": builder_input_hash,
        "action_screening_input_hash": _stable_hash(
            action_screening_input
        ),
    }


def _bounded_confidence(opinion: dict[str, Any]) -> float:
    try:
        return round(max(0.0, min(1.0, float(opinion.get("confidence", 0.7)))), 4)
    except (TypeError, ValueError):
        return 0.7


def _assignment_order_key(item: ScheduleAssignment) -> tuple[int, int, str]:
    missing = 10**12
    return (
        int(item.planned_start_time) if item.planned_start_time is not None else missing,
        int(item.planned_end_time) if item.planned_end_time is not None else missing,
        item.task_id,
    )


def _swap_timing(
    first: ScheduleAssignment, second: ScheduleAssignment
) -> dict[str, int] | None:
    values = (
        first.planned_start_time,
        first.planned_end_time,
        second.planned_start_time,
        second.planned_end_time,
    )
    if any(value is None for value in values):
        return None
    first_start, first_end, second_start, second_end = (int(value) for value in values)
    first_duration = first_end - first_start
    second_duration = second_end - second_start
    inter_task_gap = second_start - first_end
    if first_duration <= 0 or second_duration <= 0 or inter_task_gap < 0:
        return None
    new_second_start = first_start
    new_second_end = new_second_start + second_duration
    new_first_start = new_second_end + inter_task_gap
    new_first_end = new_first_start + first_duration
    return {
        "first_task_duration": first_duration,
        "second_task_duration": second_duration,
        "preserved_inter_task_gap": inter_task_gap,
        "new_second_start": new_second_start,
        "new_second_end": new_second_end,
        "new_first_start": new_first_start,
        "new_first_end": new_first_end,
    }


def _release_times(
    plan: SchedulePlan, tasks_by_id: dict[str, Task]
) -> dict[str, int]:
    result = {
        task_id: int(task.metadata.get("release_time", 0) or 0)
        for task_id, task in tasks_by_id.items()
    }
    for record in plan.task_records:
        result[record.task_id] = int(record.release_time)
    return result


def _deadline_metrics(
    assignments: Iterable[ScheduleAssignment],
    tasks_by_id: dict[str, Task],
    *,
    release_times: dict[str, int] | None = None,
    end_overrides: dict[str, int] | None = None,
) -> dict[str, Any]:
    overrides = end_overrides or {}
    releases = release_times or {}
    lateness: list[int] = []
    satisfaction_sum = 0.0
    for assignment in assignments:
        task = tasks_by_id.get(assignment.task_id)
        end = overrides.get(assignment.task_id, assignment.planned_end_time)
        if task is None or end is None:
            continue
        task_lateness = max(0, int(end) - int(task.deadline))
        lateness.append(task_lateness)
        if task_lateness <= 0:
            satisfaction_sum += 1.0
        else:
            window = max(
                int(task.deadline) - int(releases.get(task.task_id, 0)),
                1,
            )
            satisfaction_sum += max(0.0, 1.0 - task_lateness / window)
    late = [value for value in lateness if value > 0]
    evaluated = len(lateness)
    return {
        "evaluated_task_count": evaluated,
        "late_count": len(late),
        "total_lateness": sum(late),
        "max_lateness": max(late, default=0),
        "satisfaction_sum": round(satisfaction_sum, 6),
        "screening_deadline_satisfaction": round(
            satisfaction_sum / max(evaluated, 1),
            6,
        ),
    }


def _specialist_evidence_gate(
    opinion: dict[str, Any],
    *,
    agent_name: str,
    target_plan_id: str,
    target_integrity: dict[str, Any],
    deadline_risk_threshold: float,
    load_risk_threshold: float,
    load_selected_gap_epsilon: float,
) -> dict[str, Any]:
    """Require candidate-specific specialist evidence before local search.

    The builder is a deterministic execution adapter, not an LLM author.  It
    may search only when a specialist opinion contains the canonical
    evaluation of the Judge candidate and that evaluation exposes the
    corresponding risk (or a material utility gap for load balancing).
    """

    metadata = opinion.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    position = str(opinion.get("position") or "").lower()
    if position not in {"support", "suggest"}:
        return {
            "eligible": False,
            "reason": "source_opinion_does_not_support_optimization",
            "position": position or None,
            "candidate_evaluation": None,
        }
    rows = [
        item
        for item in metadata.get("candidate_evaluations", [])
        if isinstance(item, dict)
    ]
    target = next(
        (
            item
            for item in rows
            if str(item.get("plan_id") or "") == target_plan_id
        ),
        None,
    )
    if target is None:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_missing",
            "position": position,
            "candidate_evaluation": None,
        }
    expected_objective = (
        "deadline" if agent_name == "OrderPriorityAgent" else "load_balance"
    )
    if str(target.get("objective") or "") != expected_objective:
        return {
            "eligible": False,
            "reason": "candidate_evaluation_objective_mismatch",
            "expected_objective": expected_objective,
            "observed_objective": target.get("objective"),
            "position": position,
            "candidate_evaluation": target,
        }

    if "plan_version" not in target:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_plan_version_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    expected_plan_version = target_integrity.get("plan_version")
    observed_plan_version = target.get("plan_version")
    if observed_plan_version != expected_plan_version:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_plan_version_mismatch",
            "position": position,
            "expected_plan_version": expected_plan_version,
            "observed_plan_version": observed_plan_version,
            "candidate_evaluation": target,
        }

    observed_identity_hash = str(target.get("candidate_identity_hash") or "")
    expected_identity_hash = str(
        target_integrity.get("candidate_identity_hash") or ""
    )
    if not observed_identity_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_identity_hash_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    if observed_identity_hash != expected_identity_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_identity_hash_mismatch",
            "position": position,
            "expected_candidate_identity_hash": expected_identity_hash,
            "observed_candidate_identity_hash": observed_identity_hash,
            "candidate_evaluation": target,
        }

    observed_fingerprint = str(target.get("candidate_fingerprint") or "")
    target_plan_fingerprint = str(
        target_integrity.get("candidate_fingerprint") or ""
    )
    if not observed_fingerprint:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_fingerprint_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    if observed_fingerprint != target_plan_fingerprint:
        return {
            "eligible": False,
            "reason": "judge_candidate_evaluation_fingerprint_mismatch",
            "position": position,
            "expected_candidate_fingerprint": target_plan_fingerprint,
            "observed_candidate_fingerprint": observed_fingerprint,
            "candidate_evaluation": target,
        }
    metric_snapshot = target.get("metric_snapshot")
    if not isinstance(metric_snapshot, dict):
        return {
            "eligible": False,
            "reason": "judge_candidate_metric_snapshot_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    observed_metric_hash = str(target.get("metric_snapshot_hash") or "")
    if not observed_metric_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_metric_snapshot_hash_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    recomputed_metric_hash = _stable_hash(metric_snapshot)
    if recomputed_metric_hash != observed_metric_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_metric_snapshot_hash_invalid",
            "position": position,
            "observed_metric_snapshot_hash": observed_metric_hash,
            "recomputed_metric_snapshot_hash": recomputed_metric_hash,
            "candidate_evaluation": target,
        }
    expected_metric_hash = str(
        target_integrity.get("metric_snapshot_hash") or ""
    )
    if observed_metric_hash != expected_metric_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_metric_snapshot_mismatch",
            "position": position,
            "expected_metric_snapshot_hash": expected_metric_hash,
            "observed_metric_snapshot_hash": observed_metric_hash,
            "candidate_evaluation": target,
        }
    if not _evaluation_row_matches_metric_snapshot(target, metric_snapshot):
        return {
            "eligible": False,
            "reason": "judge_candidate_metric_snapshot_row_mismatch",
            "position": position,
            "candidate_evaluation": target,
        }

    observed_task_hash = str(target.get("task_evidence_hash") or "")
    if not observed_task_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_task_evidence_hash_missing",
            "position": position,
            "candidate_evaluation": target,
        }
    expected_task_hash = str(target_integrity.get("task_evidence_hash") or "")
    if observed_task_hash != expected_task_hash:
        return {
            "eligible": False,
            "reason": "judge_candidate_task_evidence_mismatch",
            "position": position,
            "expected_task_evidence_hash": expected_task_hash,
            "observed_task_evidence_hash": observed_task_hash,
            "candidate_evaluation": target,
        }
    if target.get("feasible") is not True:
        return {
            "eligible": False,
            "reason": "judge_candidate_not_hard_feasible_in_agent_evidence",
            "position": position,
            "candidate_evaluation": target,
        }
    score = _safe_float(target.get("objective_score"), default=1.0)
    risk = str(target.get("risk") or "low")
    selected_plan_id = str(
        metadata.get("selected_plan_id") or opinion.get("plan_id") or ""
    )
    selected = next(
        (
            item
            for item in rows
            if str(item.get("plan_id") or "") == selected_plan_id
            and str(item.get("objective") or "") == expected_objective
        ),
        None,
    )
    if selected is target:
        selected_integrity = {
            "valid": True,
            "reason": "judge_candidate_already_validated",
        }
    else:
        selected_integrity = _nonjudge_candidate_evaluation_integrity(
            selected,
            expected_objective=expected_objective,
            expected_task_evidence_hash=expected_task_hash,
        )
    selected_integrity_valid = bool(selected_integrity.get("valid"))
    selected_score = (
        _safe_float(selected.get("objective_score"), default=score)
        if selected is not None and selected_integrity_valid
        else score
    )
    if expected_objective == "deadline":
        triggered = risk == "deadline_miss" or score < deadline_risk_threshold
        basis = "deadline_risk_or_threshold"
        threshold = deadline_risk_threshold
        gap = 0.0
    else:
        gap = selected_score - score
        triggered = (
            risk == "load_imbalance"
            or score < load_risk_threshold
            or (
                selected_plan_id != target_plan_id
                and selected is not None
                and selected_integrity_valid
                and selected.get("feasible") is True
                and gap >= load_selected_gap_epsilon
            )
        )
        basis = "load_risk_threshold_or_selected_candidate_gap"
        threshold = load_risk_threshold
    return {
        "eligible": bool(triggered),
        "reason": "risk_predicate_satisfied" if triggered else "specialist_risk_not_observed",
        "basis": basis,
        "position": position,
        "objective": expected_objective,
        "risk": risk,
        "objective_score": score,
        "risk_threshold": threshold,
        "source_selected_plan_id": selected_plan_id or None,
        "source_selected_objective_score": (
            selected_score if selected_integrity_valid else None
        ),
        "source_selected_evaluation_integrity": selected_integrity,
        "selected_candidate_gap": round(gap, 6),
        "selected_candidate_gap_epsilon": (
            load_selected_gap_epsilon if expected_objective == "load_balance" else None
        ),
        "candidate_identity_hash": observed_identity_hash,
        "candidate_fingerprint": observed_fingerprint,
        "metric_snapshot_hash": observed_metric_hash,
        "task_evidence_hash": observed_task_hash,
        "candidate_evaluation": target,
    }


def _evaluation_row_matches_metric_snapshot(
    row: dict[str, Any], snapshot: dict[str, Any]
) -> bool:
    """Reject a row whose headline fields were edited after snapshotting."""

    if str(row.get("objective") or "") != str(
        snapshot.get("objective") or ""
    ):
        return False
    if bool(row.get("feasible")) is not bool(snapshot.get("feasible")):
        return False
    if str(row.get("risk") or "low") != str(snapshot.get("risk") or "low"):
        return False
    return abs(
        _safe_float(row.get("objective_score"), default=-1.0)
        - _safe_float(snapshot.get("objective_score"), default=-2.0)
    ) <= 1e-9


def _nonjudge_candidate_evaluation_integrity(
    row: dict[str, Any] | None,
    *,
    expected_objective: str,
    expected_task_evidence_hash: str,
) -> dict[str, Any]:
    """Validate a comparison candidate before its score can trigger work.

    The selected alternative is not the execution target, so the builder does
    not possess an authoritative plan payload for it.  It nevertheless
    requires a self-consistent version/identity binding, executable
    fingerprint, metric snapshot, and the same current task evidence as the
    Judge candidate.  Missing evidence disables the gap predicate rather than
    trusting a legacy or edited score.
    """

    if not isinstance(row, dict):
        return {"valid": False, "reason": "selected_candidate_evaluation_missing"}
    plan_id = str(row.get("plan_id") or "")
    if not plan_id:
        return {"valid": False, "reason": "selected_candidate_plan_id_missing"}
    if str(row.get("objective") or "") != expected_objective:
        return {
            "valid": False,
            "reason": "selected_candidate_objective_mismatch",
        }
    if "plan_version" not in row:
        return {
            "valid": False,
            "reason": "selected_candidate_plan_version_missing",
        }
    expected_identity_hash = _stable_hash(
        {"plan_id": plan_id, "plan_version": row.get("plan_version")}
    )
    if str(row.get("candidate_identity_hash") or "") != expected_identity_hash:
        return {
            "valid": False,
            "reason": "selected_candidate_identity_hash_invalid",
        }
    if not str(row.get("candidate_fingerprint") or ""):
        return {
            "valid": False,
            "reason": "selected_candidate_fingerprint_missing",
        }
    snapshot = row.get("metric_snapshot")
    if not isinstance(snapshot, dict):
        return {
            "valid": False,
            "reason": "selected_candidate_metric_snapshot_missing",
        }
    observed_metric_hash = str(row.get("metric_snapshot_hash") or "")
    if not observed_metric_hash or observed_metric_hash != _stable_hash(snapshot):
        return {
            "valid": False,
            "reason": "selected_candidate_metric_snapshot_hash_invalid",
        }
    if not _evaluation_row_matches_metric_snapshot(row, snapshot):
        return {
            "valid": False,
            "reason": "selected_candidate_metric_snapshot_row_mismatch",
        }
    observed_task_hash = str(row.get("task_evidence_hash") or "")
    if not observed_task_hash or observed_task_hash != expected_task_evidence_hash:
        return {
            "valid": False,
            "reason": "selected_candidate_task_evidence_mismatch",
        }
    if row.get("feasible") is not True:
        return {"valid": False, "reason": "selected_candidate_not_feasible"}
    return {
        "valid": True,
        "reason": "selected_candidate_integrity_valid",
        "candidate_identity_hash": expected_identity_hash,
        "metric_snapshot_hash": observed_metric_hash,
        "task_evidence_hash": observed_task_hash,
    }


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_VOLATILE_OPINION_KEYS = {
    "opinion_id",
    "source_opinion_id",
    "message_id",
    "request_id",
    "response_id",
    "trace_id",
    "span_id",
    "correlation_id",
    "thread_id",
    "run_id",
    "timestamp",
    "created_at",
    "updated_at",
    "started_at",
    "completed_at",
    "request_metadata",
    "response_metadata",
    "request_trace",
    "http_headers",
    "latency_ms",
    "duration_ms",
    "elapsed_ms",
    "token_used",
    "token_usage",
    "retry_count",
    "request_attempt",
}


def _stable_opinion_semantic_hash(opinion: dict[str, Any]) -> str:
    """Hash decision semantics while retaining UUIDs as separate provenance.

    Transport identifiers, timestamps, retry counters, and request traces are
    observational metadata.  They must not manufacture a different opinion
    hash when the Agent's candidate evaluation and recommendation are equal.
    Domain identifiers such as plan/task/robot IDs remain part of the digest.
    """

    return _stable_hash(_semantic_opinion_payload(opinion))


def _semantic_opinion_payload(value: Any) -> Any:
    if isinstance(value, dict):
        payload: dict[str, Any] = {}
        for raw_key, item in sorted(
            value.items(), key=lambda pair: str(pair[0])
        ):
            key = str(raw_key)
            normalized = key.lower()
            if (
                normalized in _VOLATILE_OPINION_KEYS
                or normalized == "uuid"
                or normalized.endswith("_uuid")
                or normalized.endswith("_timestamp")
            ):
                continue
            payload[key] = _semantic_opinion_payload(item)
        return payload
    if isinstance(value, (list, tuple)):
        return [_semantic_opinion_payload(item) for item in value]
    return value


def _safe_float(value: Any, *, default: float) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


def _deadline_key(metrics: dict[str, int]) -> tuple[int, int, int]:
    return (
        int(metrics["late_count"]),
        int(metrics["total_lateness"]),
        int(metrics["max_lateness"]),
    )


def _load_metrics(counts: Counter[str], robot_ids: list[str]) -> dict[str, Any]:
    values = [int(counts[robot_id]) for robot_id in robot_ids]
    if not values:
        return {
            "robot_count": 0,
            "max_load": 0,
            "min_load": 0,
            "load_range": 0,
            "load_variance": 0.0,
            "assignment_distribution": {},
        }
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    maximum = max(values)
    load_balance_score = (
        1.0 - (variance ** 0.5) / max(maximum, 1)
    )
    return {
        "robot_count": len(values),
        "max_load": maximum,
        "min_load": min(values),
        "load_range": max(values) - min(values),
        "load_variance": round(variance, 8),
        "load_balance_score": round(
            max(0.0, min(1.0, load_balance_score)), 4
        ),
        "assignment_distribution": {
            robot_id: int(counts[robot_id]) for robot_id in robot_ids
        },
    }


def _load_key(metrics: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(metrics["max_load"]),
        int(metrics["load_range"]),
        float(metrics["load_variance"]),
    )
