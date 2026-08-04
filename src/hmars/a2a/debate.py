"""Auditable G0--G5 A2A debate treatments over real schedule candidates.

The coordinator never mutates a schedule and never invents a plan identifier.
Round 2 produces proposals only; an :class:`OptimizationLoop` must validate,
execute, regenerate, and rescore them before a new plan can exist.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable, Literal

from hmars.a2a.message import AgentMessage, create_message
from hmars.a2a.message_bus import A2AMessageBus
from hmars.a2a.schemas import A2AMessagePayload, EvidenceReference
from hmars.core.enums import AgentRole, MessageType
from hmars.rag.serialization import to_jsonable


DebateTreatmentId = Literal["G0", "G1", "G2", "G3", "G4", "G5"]


class A2ADebateCoordinator:
    """Turn independently produced specialist opinions into staged evidence."""

    objective_metric = {
        "order_priority": (
            "game_order_fulfillment_score",
            "game_deadline_satisfaction_score",
            "deadline_satisfaction_score",
        ),
        "deadline": (
            "game_deadline_satisfaction_score",
            "deadline_satisfaction_score",
        ),
        "robot_resource": ("game_load_balance_score", "load_balance_score"),
        "load_balance": ("game_load_balance_score", "load_balance_score"),
        "traffic_safety": ("game_traffic_safety_score", "traffic_safety_score"),
        "charging_resource": ("game_energy_safety_score", "energy_safety_score"),
        "energy_safety": ("game_energy_safety_score", "energy_safety_score"),
        "rule_compliance": (
            "game_rule_compliance_score",
            "rule_compliance_score",
        ),
        "dispatch": ("canonical_score", "game_total_score"),
        "global_game_balance": ("canonical_score", "game_total_score"),
    }
    challenge_target = {
        "TrafficSafetyAgent": "RobotResourceAgent",
        "ChargingResourceAgent": "OrderPriorityAgent",
        "RuleRAGAgent": "DispatcherAgent",
        "RobotResourceAgent": "OrderPriorityAgent",
        "OrderPriorityAgent": "TrafficSafetyAgent",
        "DispatcherAgent": "RuleRAGAgent",
    }

    def __init__(self, message_bus: A2AMessageBus | None = None):
        self.message_bus = message_bus

    def run(
        self,
        plan: dict[str, Any],
        candidates: list[dict[str, Any]],
        opinions: list[dict[str, Any]],
        *,
        treatment_id: DebateTreatmentId = "G5",
        enabled_agent_roles: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Execute exactly the rounds enabled by the requested treatment."""

        if treatment_id not in {"G0", "G1", "G2", "G3", "G4", "G5"}:
            raise ValueError(f"Unsupported debate treatment: {treatment_id}")
        plan_id = str(plan.get("plan_id") or "unknown")
        plan_version = str(plan.get("plan_version") or f"{plan_id}:v0")
        candidate_index = {
            str(item.get("plan_id")): item
            for item in candidates
            if isinstance(item, dict) and item.get("plan_id")
        }
        feasibility = {
            candidate_id: _candidate_feasibility(candidate)
            for candidate_id, candidate in candidate_index.items()
        }
        eligible, excluded = _filter_opinions(
            opinions,
            enabled_agent_roles=enabled_agent_roles,
            candidate_ids=set(candidate_index),
        )
        base = {
            "treatment_id": treatment_id,
            "plan_version": plan_version,
            "input_opinion_count": len(
                [item for item in opinions if isinstance(item, dict)]
            ),
            "eligible_opinion_count": len(eligible),
            "excluded_opinion_count": len(excluded),
            "excluded_opinions": excluded,
            "candidate_feasibility": feasibility,
            "judge_consumption_enabled": treatment_id == "G5",
            "deterministic_selection_enabled": treatment_id in {
                "G1",
                "G2",
                "G3",
                "G4",
            },
            "selection_policy": {
                "G0": "none",
                "G1": "majority_vote",
                "G2": "utility_aggregation",
                "G3": "challenge_adjusted_utility",
                "G4": "compromise_utility",
                "G5": "judge",
            }[treatment_id],
        }
        if treatment_id == "G0":
            return {
                **base,
                "round_count": 0,
                "round_message_counts": {"0": 0, "1": 0, "2": 0},
                "messages": [],
                "votes_by_candidate": {},
                "vote_count_by_candidate": {},
                "utility_change_by_candidate": {
                    candidate_id: 0.0 for candidate_id in candidate_index
                },
                "utility_decomposition": {},
                "candidate_ranking": [],
                "recommended_candidate_id": None,
                "conflict_count": 0,
                "response_count": 0,
                "compromise_directives": [],
                "compromise_actions": [],
                "compromise_status": "not_generated",
                "status": "disabled_by_debate_treatment",
            }

        messages: list[AgentMessage] = []
        votes: dict[str, list[dict[str, Any]]] = {
            candidate_id: [] for candidate_id in candidate_index
        }
        utility_by_candidate = {
            candidate_id: 0.0 for candidate_id in candidate_index
        }
        utility_decomposition: dict[str, dict[str, list[dict[str, Any]]]] = {
            candidate_id: {} for candidate_id in candidate_index
        }

        # Round 0 remains bound to each agent's actual selected candidate.
        for opinion in eligible:
            selected_id = _selected_candidate_id(opinion)
            confidence = _bounded_confidence(opinion.get("confidence"))
            votes[selected_id].append(
                {
                    "agent_name": str(opinion.get("agent_name")),
                    "role": str(opinion.get("role") or ""),
                    "position": str(opinion.get("position") or "suggest"),
                    "confidence": confidence,
                    "candidate_feasible": feasibility[selected_id]["feasible"],
                }
            )
            contributions = self._round0_contributions(
                opinion,
                candidate_index,
                feasibility,
            )
            for candidate_id, contribution in contributions.items():
                utility_by_candidate[candidate_id] += contribution
                _record_utility(
                    utility_decomposition,
                    candidate_id,
                    str(opinion.get("agent_name")),
                    round_id=0,
                    kind="independent_evaluation",
                    value=contribution,
                )
            messages.append(
                self._message(
                    opinion,
                    to_agent="JudgeAgent",
                    round_id=0,
                    plan_version=plan_version,
                    candidate_id=selected_id,
                    position=str(opinion.get("position") or "suggest"),
                    argument=str(opinion.get("reason") or "Specialist analysis."),
                    utility_change=contributions.get(selected_id, 0.0),
                    message_type=_message_type(
                        str(opinion.get("position") or "suggest")
                    ),
                    metadata={
                        "evaluation_kind": "independent_candidate_evaluation",
                        "candidate_feasible": feasibility[selected_id]["feasible"],
                    },
                )
            )

        vote_counts = {
            candidate_id: len(rows)
            for candidate_id, rows in votes.items()
            if rows
        }
        recommended_id = self._majority_candidate(
            candidate_index,
            feasibility,
            vote_counts,
        )
        status = "majority_vote_complete"
        round_count = 1
        conflict_count = 0
        response_count = 0
        compromise_directives: list[dict[str, Any]] = []
        compromise_actions: list[dict[str, Any]] = []
        compromise_rejections: list[dict[str, Any]] = []
        compromise_status = "not_generated"
        no_compromise_audit: dict[str, Any] | None = None

        if treatment_id in {"G2", "G3", "G4", "G5"}:
            recommended_id = self._utility_candidate(
                candidate_index,
                feasibility,
                utility_by_candidate,
                vote_counts,
            )
            status = "utility_aggregation_complete"

        if treatment_id in {"G3", "G4", "G5"}:
            pairs = self._challenge_response_pairs(
                eligible,
                plan_version,
                feasibility,
            )
            for challenge, response, candidate_id, challenge_delta, response_delta in pairs:
                messages.extend((challenge, response))
                utility_by_candidate[candidate_id] += challenge_delta + response_delta
                _record_utility(
                    utility_decomposition,
                    candidate_id,
                    challenge.from_agent,
                    round_id=1,
                    kind="challenge",
                    value=challenge_delta,
                    message_id=challenge.message_id,
                )
                _record_utility(
                    utility_decomposition,
                    candidate_id,
                    response.from_agent,
                    round_id=1,
                    kind="response",
                    value=response_delta,
                    message_id=response.message_id,
                )
            conflict_count = len(pairs)
            response_count = len(pairs)
            round_count = 2
            recommended_id = self._utility_candidate(
                candidate_index,
                feasibility,
                utility_by_candidate,
                vote_counts,
            )
            status = "challenge_response_complete"

        if treatment_id in {"G4", "G5"}:
            (
                compromise_directives,
                compromise_actions,
                compromise_rejections,
                contributing_opinions,
            ) = _collect_compromise_proposals(
                eligible,
                candidate_ids=set(candidate_index),
                recommended_candidate_id=recommended_id,
            )
            # Emit a negative Round2 result too: no plan is silently invented.
            source = (
                max(
                    contributing_opinions or eligible,
                    key=lambda item: _bounded_confidence(item.get("confidence")),
                )
                if (contributing_opinions or eligible)
                else {
                    "agent_name": "DispatcherAgent",
                    "role": "dispatcher",
                    "confidence": 0.0,
                    "objective": "global_game_balance",
                    "reason": "No eligible specialist proposal was available.",
                    "evidence": [],
                }
            )
            native_proposal_count = (
                len(compromise_directives) + len(compromise_actions)
            )
            proposal_status = (
                "proposed_not_executed"
                if native_proposal_count
                else "no_compromise_proposed"
            )
            if recommended_id is not None:
                messages.append(
                    self._message(
                        source,
                        to_agent="JudgeAgent",
                        round_id=2,
                        plan_version=plan_version,
                        candidate_id=recommended_id,
                        position="suggest",
                        argument=(
                            (
                                f"Round 2 collected {len(compromise_directives)} "
                                f"parameter directive(s) and "
                                f"{len(compromise_actions)} candidate-specific "
                                "structural action(s) for Judge review alongside "
                                f"recommended candidate {recommended_id}. Proposals "
                                "remain bound to their evidenced source candidate; "
                                "no proposal applies to the Judge selection until "
                                "post-Judge target reconciliation, validation, and "
                                "OptimizationLoop regeneration succeed."
                            )
                            if native_proposal_count
                            else (
                                "Round 2 inspected every eligible specialist's "
                                "typed optimization guidance and found no valid "
                                "native compromise proposal. The recommended "
                                f"candidate {recommended_id} remains unchanged by "
                                "Round 2; no OptimizationLoop outcome may be "
                                "attributed to compromise execution."
                            )
                        ),
                        utility_change=0.0,
                        message_type=MessageType.SUGGESTION,
                        metadata={
                            "proposal_status": proposal_status,
                            "directive_count": len(compromise_directives),
                            "action_count": len(compromise_actions),
                            "rejected_proposal_count": len(compromise_rejections),
                            "execution_binding_status": (
                                "pending_judge_target_reconciliation"
                                if native_proposal_count
                                else "not_applicable_no_native_proposal"
                            ),
                        },
                    )
                )
            round_count = 3
            compromise_status = proposal_status
            if not native_proposal_count:
                no_compromise_audit = _build_no_compromise_audit(
                    eligible,
                    messages,
                    conflict_count=conflict_count,
                    response_count=response_count,
                    rejections=compromise_rejections,
                    recommended_candidate_id=recommended_id,
                )
            status = (
                "awaiting_judge_round_3"
                if treatment_id == "G5"
                else proposal_status
            )

        for message in messages:
            if self.message_bus is not None:
                self.message_bus.publish(message)
        ranking = _candidate_ranking(
            candidate_index,
            feasibility,
            utility_by_candidate,
            vote_counts,
        )
        round_message_counts = Counter(
            int(message.payload.round_id) for message in messages
        )
        return {
            **base,
            "round_count": round_count,
            "round_message_counts": {
                str(round_id): round_message_counts.get(round_id, 0)
                for round_id in range(3)
            },
            "messages": to_jsonable(messages),
            "votes_by_candidate": votes,
            "vote_count_by_candidate": vote_counts,
            "utility_change_by_candidate": {
                key: round(value, 6)
                for key, value in utility_by_candidate.items()
            },
            "utility_decomposition": utility_decomposition,
            "candidate_ranking": ranking,
            "recommended_candidate_id": recommended_id,
            "conflict_count": conflict_count,
            "response_count": response_count,
            "compromise_directives": compromise_directives,
            "compromise_actions": compromise_actions,
            "compromise_rejections": compromise_rejections,
            "compromise_status": compromise_status,
            "compromise_generation_status": compromise_status,
            **(
                {
                    "round2_no_compromise_audit": no_compromise_audit,
                    "compromise_execution_status": (
                        "no_compromise_proposed"
                    ),
                    "round2_compromise_execution_status": (
                        "no_compromise_proposed"
                    ),
                }
                if no_compromise_audit is not None
                else {}
            ),
            "status": status,
        }

    def _round0_contributions(
        self,
        opinion: dict[str, Any],
        candidates: dict[str, dict[str, Any]],
        feasibility: dict[str, dict[str, Any]],
    ) -> dict[str, float]:
        confidence = _bounded_confidence(opinion.get("confidence"))
        supplied = _opinion_candidate_utilities(opinion)
        raw: dict[str, float] = {}
        objective = str(opinion.get("objective") or opinion.get("role") or "")
        metric_names = self.objective_metric.get(
            objective,
            ("canonical_score", "game_total_score"),
        )
        for candidate_id, candidate in candidates.items():
            if candidate_id in supplied:
                raw[candidate_id] = supplied[candidate_id]
                continue
            metrics = (
                candidate.get("metrics", {})
                if isinstance(candidate.get("metrics"), dict)
                else {}
            )
            raw[candidate_id] = _first_metric(metrics, metric_names)
        values = list(raw.values())
        low = min(values, default=0.0)
        high = max(values, default=0.0)
        spread = high - low
        contributions: dict[str, float] = {}
        for candidate_id, value in raw.items():
            if not feasibility[candidate_id]["feasible"]:
                contributions[candidate_id] = round(-1.0 * confidence, 6)
            elif spread > 1e-12:
                contributions[candidate_id] = round(
                    ((value - low) / spread) * confidence,
                    6,
                )
            else:
                # Equal utilities cannot manufacture a source preference.
                contributions[candidate_id] = round(0.5 * confidence, 6)
        return contributions

    def _challenge_response_pairs(
        self,
        opinions: list[dict[str, Any]],
        plan_version: str,
        feasibility: dict[str, dict[str, Any]],
    ) -> list[tuple[AgentMessage, AgentMessage, str, float, float]]:
        by_agent = {
            str(item.get("agent_name")): item
            for item in opinions
            if item.get("agent_name")
        }
        pairs: list[
            tuple[AgentMessage, AgentMessage, str, float, float]
        ] = []
        seen: set[tuple[str, str, str]] = set()
        for challenger in opinions:
            from_agent = str(challenger.get("agent_name") or "")
            target_name = self.challenge_target.get(from_agent)
            target = by_agent.get(str(target_name or ""))
            if target is None:
                continue
            challenger_choice = _selected_candidate_id(challenger)
            target_choice = _selected_candidate_id(target)
            if (
                challenger_choice == target_choice
                and str(challenger.get("position") or "") not in {"oppose", "suggest"}
            ):
                continue
            pair_key = (from_agent, str(target_name), target_choice)
            if pair_key in seen:
                continue
            seen.add(pair_key)
            pair_id = f"{from_agent}->{target_name}:{target_choice}"
            challenger_confidence = _bounded_confidence(
                challenger.get("confidence")
            )
            target_confidence = _bounded_confidence(target.get("confidence"))
            challenge_delta = round(-0.10 * challenger_confidence, 6)
            response_delta = round(0.10 * target_confidence, 6)
            challenge = self._message(
                challenger,
                to_agent=str(target_name),
                round_id=1,
                plan_version=plan_version,
                candidate_id=target_choice,
                position="oppose",
                argument=(
                    f"{from_agent} challenges {target_name}'s selection "
                    f"{target_choice}: "
                    f"{challenger.get('reason') or 'objective conflict requires review'}"
                ),
                utility_change=challenge_delta,
                message_type=MessageType.OBJECTION,
                metadata={
                    "pair_id": pair_id,
                    "pair_kind": "challenge",
                    "challenger_selected_candidate_id": challenger_choice,
                    "candidate_feasible": feasibility[target_choice]["feasible"],
                },
            )
            response = self._message(
                target,
                to_agent=from_agent,
                round_id=1,
                plan_version=plan_version,
                candidate_id=target_choice,
                position="support",
                argument=(
                    f"{target_name} responds using its recorded opinion for "
                    f"{target_choice}: "
                    f"{target.get('reason') or 'the specialist evidence supports this selection'}"
                ),
                utility_change=response_delta,
                message_type=MessageType.RESPONSE,
                metadata={
                    "pair_id": pair_id,
                    "pair_kind": "response",
                    "response_source_opinion_id": target.get("opinion_id"),
                    "candidate_feasible": feasibility[target_choice]["feasible"],
                },
                parent_message_id=challenge.message_id,
            )
            pairs.append(
                (
                    challenge,
                    response,
                    target_choice,
                    challenge_delta,
                    response_delta,
                )
            )
        return pairs

    @staticmethod
    def _majority_candidate(
        candidates: dict[str, dict[str, Any]],
        feasibility: dict[str, dict[str, Any]],
        vote_counts: dict[str, int],
    ) -> str | None:
        eligible = [
            candidate_id
            for candidate_id in candidates
            if feasibility[candidate_id]["feasible"]
        ]
        if not eligible:
            return None
        return max(
            eligible,
            key=lambda candidate_id: (
                vote_counts.get(candidate_id, 0),
                _candidate_base_score(candidates[candidate_id]),
                candidate_id,
            ),
        )

    @staticmethod
    def _utility_candidate(
        candidates: dict[str, dict[str, Any]],
        feasibility: dict[str, dict[str, Any]],
        utility_by_candidate: dict[str, float],
        vote_counts: dict[str, int],
    ) -> str | None:
        eligible = [
            candidate_id
            for candidate_id in candidates
            if feasibility[candidate_id]["feasible"]
        ]
        if not eligible:
            return None
        return max(
            eligible,
            key=lambda candidate_id: (
                utility_by_candidate.get(candidate_id, 0.0),
                vote_counts.get(candidate_id, 0),
                _candidate_base_score(candidates[candidate_id]),
                candidate_id,
            ),
        )

    def _message(
        self,
        opinion: dict[str, Any],
        *,
        to_agent: str,
        round_id: int,
        plan_version: str,
        candidate_id: str,
        position: str,
        argument: str,
        utility_change: float,
        message_type: MessageType,
        metadata: dict[str, Any] | None = None,
        parent_message_id: str | None = None,
    ) -> AgentMessage:
        evidence = [
            EvidenceReference(**item)
            for item in opinion.get("evidence", [])
            if isinstance(item, dict)
        ]
        payload_metadata = {
            "source_opinion_id": opinion.get("opinion_id"),
            **(metadata or {}),
        }
        payload = A2AMessagePayload(
            objective=str(opinion.get("objective") or "global_game_balance"),
            plan_id=candidate_id,
            position=position,
            reason=argument,
            recommendation=opinion.get("recommendation"),
            round_id=round_id,
            plan_version=plan_version,
            candidate_id=candidate_id,
            argument=argument,
            utility_change=utility_change,
            metadata=payload_metadata,
        )
        return create_message(
            from_agent=str(opinion.get("agent_name") or "UnknownAgent"),
            to_agent=to_agent,
            message_type=message_type,
            intent=f"debate_round_{round_id}",
            payload=payload,
            evidence=evidence,
            confidence=_bounded_confidence(opinion.get("confidence")),
            thread_id=f"debate:{candidate_id}",
            parent_message_id=parent_message_id,
            from_role=_role(opinion.get("role")),
            to_role=AgentRole.JUDGE if to_agent == "JudgeAgent" else _agent_role(to_agent),
            metadata={
                "round_id": round_id,
                "plan_version": plan_version,
                "candidate_id": candidate_id,
                **(metadata or {}),
            },
        )


def _filter_opinions(
    opinions: list[dict[str, Any]],
    *,
    enabled_agent_roles: Iterable[str] | None,
    candidate_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    enabled = (
        None
        if enabled_agent_roles is None
        else {str(value) for value in enabled_agent_roles}
    )
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        agent_name = str(opinion.get("agent_name") or "")
        role = str(opinion.get("role") or "")
        candidate_id = _selected_candidate_id(opinion)
        reason = None
        if not agent_name:
            reason = "missing_agent_name"
        elif enabled is not None and role not in enabled:
            reason = "role_disabled_by_experiment_treatment"
        elif candidate_id not in candidate_ids:
            reason = "selected_candidate_not_in_candidate_set"
        if reason:
            excluded.append(
                {
                    "opinion_id": opinion.get("opinion_id"),
                    "agent_name": agent_name or None,
                    "role": role or None,
                    "selected_candidate_id": candidate_id or None,
                    "reason": reason,
                }
            )
        else:
            eligible.append(opinion)
    return eligible, excluded


def _selected_candidate_id(opinion: dict[str, Any]) -> str:
    metadata = (
        opinion.get("metadata", {})
        if isinstance(opinion.get("metadata"), dict)
        else {}
    )
    return str(
        metadata.get("selected_plan_id")
        or opinion.get("candidate_id")
        or opinion.get("plan_id")
        or ""
    )


def _candidate_feasibility(candidate: dict[str, Any]) -> dict[str, Any]:
    metrics = (
        candidate.get("metrics", {})
        if isinstance(candidate.get("metrics"), dict)
        else {}
    )
    missing = [
        key
        for key in ("hard_constraint_feasible", "hard_violation_count")
        if key not in metrics
    ]
    violation_count = _optional_float(metrics.get("hard_violation_count"))
    feasible = (
        not missing
        and metrics.get("hard_constraint_feasible") is True
        and violation_count is not None
        and violation_count == 0
    )
    if missing:
        reason = f"missing_required_fields:{','.join(missing)}"
    elif metrics.get("hard_constraint_feasible") is not True:
        reason = "hard_constraint_feasible_not_true"
    elif violation_count is None:
        reason = "hard_violation_count_not_numeric"
    elif violation_count != 0:
        reason = "hard_violation_count_not_zero"
    else:
        reason = "explicitly_feasible"
    return {
        "feasible": feasible,
        "reason": reason,
        "missing_fields": missing,
        "hard_violation_count": violation_count,
    }


def _opinion_candidate_utilities(opinion: dict[str, Any]) -> dict[str, float]:
    metadata = (
        opinion.get("metadata", {})
        if isinstance(opinion.get("metadata"), dict)
        else {}
    )
    rows = metadata.get("candidate_evaluations", [])
    result: dict[str, float] = {}
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, dict) or not row.get("plan_id"):
            continue
        utility = _optional_float(
            row.get("agent_utility", row.get("objective_score"))
        )
        if utility is not None:
            result[str(row["plan_id"])] = utility
    return result


def _collect_compromise_proposals(
    opinions: list[dict[str, Any]],
    *,
    candidate_ids: set[str],
    recommended_candidate_id: str | None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    directives: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    contributors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for opinion in opinions:
        metadata = (
            opinion.get("metadata", {})
            if isinstance(opinion.get("metadata"), dict)
            else {}
        )
        raw_values: list[Any] = []
        for key in ("optimization_directives", "optimization_actions"):
            value = metadata.get(key, [])
            if isinstance(value, list):
                raw_values.extend(value)
        singular = metadata.get("optimization_action")
        if isinstance(singular, dict):
            raw_values.append(singular)
        contributed = False
        for raw in raw_values:
            if not isinstance(raw, dict):
                rejected.append(
                    {
                        "agent_name": opinion.get("agent_name"),
                        "proposal": raw,
                        "reason": "proposal_not_mapping",
                    }
                )
                continue
            value = dict(raw)
            source_agent = str(opinion.get("agent_name") or "")
            source_role = str(opinion.get("role") or "")
            claimed_agent = str(value.get("agent") or "")
            provenance = {
                "source_agent_name": source_agent,
                "source_agent_role": source_role,
                "source_opinion_id": opinion.get("opinion_id"),
            }
            if claimed_agent and claimed_agent != source_agent:
                provenance["claimed_agent_name"] = claimed_agent
            # A proposal is owned by the opinion that actually entered the
            # debate.  Never trust an agent name repeated inside an LLM payload:
            # otherwise a role removed by an ablation could masquerade as an
            # enabled role when Round 2 is executed.
            value["agent"] = source_agent
            value["debate_provenance"] = provenance
            raw_evidence = value.get("evidence", {})
            evidence = dict(raw_evidence) if isinstance(raw_evidence, dict) else {
                "source_proposal_evidence": raw_evidence,
            }
            evidence["debate_provenance"] = provenance
            value["evidence"] = evidence
            target_plan = value.get("target_plan_id")
            if target_plan and str(target_plan) not in candidate_ids:
                rejected.append(
                    {
                        "agent_name": opinion.get("agent_name"),
                        "proposal": value,
                        "reason": "target_plan_not_in_candidate_set",
                    }
                )
                continue
            is_action = bool(value.get("action_type"))
            required = (
                {"agent", "action_type", "reason"}
                if is_action
                else {
                    "agent",
                    "target",
                    "parameter",
                    "operation",
                    "value",
                    "reason",
                }
            )
            missing = sorted(key for key in required if key not in value)
            if missing:
                rejected.append(
                    {
                        "agent_name": opinion.get("agent_name"),
                        "proposal": value,
                        "reason": f"missing_required_fields:{','.join(missing)}",
                    }
                )
                continue
            fingerprint = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
                separators=(",", ":"),
            )
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            (actions if is_action else directives).append(value)
            contributed = True
        if contributed:
            contributors.append(opinion)
    return directives, actions, rejected, contributors


def _build_no_compromise_audit(
    opinions: list[dict[str, Any]],
    messages: list[AgentMessage],
    *,
    conflict_count: int,
    response_count: int,
    rejections: list[dict[str, Any]],
    recommended_candidate_id: str | None,
) -> dict[str, Any]:
    """Close a genuine Round-2 no-op without claiming mechanism delivery."""

    opinion_ids = [
        str(opinion.get("opinion_id") or "") for opinion in opinions
    ]
    round_messages = {
        round_id: [
            message
            for message in messages
            if int(message.payload.round_id or 0) == round_id
        ]
        for round_id in (0, 1, 2)
    }

    def message_ids(round_id: int) -> list[str]:
        return [message.message_id for message in round_messages[round_id]]

    def source_opinion_ids(round_id: int) -> list[str]:
        return [
            str(message.payload.metadata.get("source_opinion_id") or "")
            for message in round_messages[round_id]
        ]

    round0_sources = source_opinion_ids(0)
    round1_sources = source_opinion_ids(1)
    lifecycle_closed = bool(
        recommended_candidate_id
        and opinion_ids
        and all(opinion_ids)
        and len(opinion_ids) == len(set(opinion_ids))
        and len(round_messages[0]) == len(opinion_ids)
        and set(round0_sources) == set(opinion_ids)
        and all(message_ids(0))
        and conflict_count == response_count
        and len(round_messages[1]) == 2 * conflict_count
        and all(round1_sources)
        and set(round1_sources).issubset(set(opinion_ids))
        and all(message_ids(1))
        and len(round_messages[2]) == 1
        and all(message_ids(2))
    )
    return {
        "status": "no_compromise_proposed",
        "proposal_origin": "native_round2",
        "lifecycle_closed": lifecycle_closed,
        "reason": "no_valid_native_round2_compromise_guidance",
        "eligible_opinion_count": len(opinion_ids),
        "eligible_opinion_ids": opinion_ids,
        "round0_message_ids": message_ids(0),
        "round0_source_opinion_ids": round0_sources,
        "round1_message_ids": message_ids(1),
        "round1_source_opinion_ids": round1_sources,
        "round2_message_ids": message_ids(2),
        "conflict_count": conflict_count,
        "response_count": response_count,
        "proposal_collections_inspected": [
            "metadata.optimization_directives",
            "metadata.optimization_actions",
            "metadata.optimization_action",
        ],
        "native_directive_count": 0,
        "native_action_count": 0,
        "native_proposal_count": 0,
        "native_executable_proposal_count": 0,
        "native_accepted_count": 0,
        "native_consumed_count": 0,
        "native_changed_count": 0,
        "native_adopted_count": 0,
        "rejection_count": len(rejections),
        "rejections": to_jsonable(rejections),
        "recommended_candidate_id": recommended_candidate_id,
    }


def _candidate_ranking(
    candidates: dict[str, dict[str, Any]],
    feasibility: dict[str, dict[str, Any]],
    utility: dict[str, float],
    vote_counts: dict[str, int],
) -> list[dict[str, Any]]:
    rows = [
        {
            "candidate_id": candidate_id,
            "feasible": feasibility[candidate_id]["feasible"],
            "feasibility_reason": feasibility[candidate_id]["reason"],
            "vote_count": vote_counts.get(candidate_id, 0),
            "utility": round(utility.get(candidate_id, 0.0), 6),
            "base_score": round(_candidate_base_score(candidate), 6),
        }
        for candidate_id, candidate in candidates.items()
    ]
    return sorted(
        rows,
        key=lambda row: (
            row["feasible"],
            row["utility"],
            row["vote_count"],
            row["base_score"],
            row["candidate_id"],
        ),
        reverse=True,
    )


def _record_utility(
    target: dict[str, dict[str, list[dict[str, Any]]]],
    candidate_id: str,
    agent_name: str,
    *,
    round_id: int,
    kind: str,
    value: float,
    message_id: str | None = None,
) -> None:
    target[candidate_id].setdefault(agent_name, []).append(
        {
            "round_id": round_id,
            "kind": kind,
            "utility_change": round(value, 6),
            **({"message_id": message_id} if message_id else {}),
        }
    )


def _candidate_base_score(candidate: dict[str, Any]) -> float:
    metrics = (
        candidate.get("metrics", {})
        if isinstance(candidate.get("metrics"), dict)
        else {}
    )
    return _first_metric(
        metrics,
        ("canonical_score", "game_total_score"),
        fallback=candidate.get("total_score"),
    )


def _first_metric(
    metrics: dict[str, Any],
    names: Iterable[str],
    fallback: Any = 0.0,
) -> float:
    for name in names:
        value = _optional_float(metrics.get(name))
        if value is not None:
            return value
    return _num(fallback)


def _message_type(position: str) -> MessageType:
    return {
        "support": MessageType.SUPPORT,
        "oppose": MessageType.OBJECTION,
        "suggest": MessageType.SUGGESTION,
        "decide": MessageType.DECISION,
    }.get(position, MessageType.EVIDENCE)


def _agent_role(agent_name: str) -> AgentRole | None:
    mapping = {
        "DispatcherAgent": AgentRole.DISPATCHER,
        "OrderPriorityAgent": AgentRole.ORDER_PRIORITY,
        "RobotResourceAgent": AgentRole.ROBOT_RESOURCE,
        "TrafficSafetyAgent": AgentRole.TRAFFIC_SAFETY,
        "ChargingResourceAgent": AgentRole.CHARGING_RESOURCE,
        "RuleRAGAgent": AgentRole.RULE_RAG,
        "JudgeAgent": AgentRole.JUDGE,
        "ReportAgent": AgentRole.REPORT,
    }
    return mapping.get(agent_name)


def _role(value: Any) -> AgentRole | None:
    try:
        return AgentRole(value)
    except (TypeError, ValueError):
        return None


def _bounded_confidence(value: Any) -> float:
    return round(max(0.0, min(1.0, _num(value, 0.5))), 6)


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _num(value: Any, default: float = 0.0) -> float:
    converted = _optional_float(value)
    return default if converted is None else converted
