"""Multi-round A2A challenge and compromise over schedule candidates."""

from __future__ import annotations

from typing import Any

from hmars.a2a.message import AgentMessage, create_message
from hmars.a2a.message_bus import A2AMessageBus
from hmars.a2a.schemas import A2AMessagePayload, EvidenceReference
from hmars.core.enums import AgentRole, MessageType
from hmars.rag.serialization import to_jsonable


class A2ADebateCoordinator:
    """Turn specialist opinions into analysis, challenge, and compromise rounds."""

    objective_metric = {
        "order_priority": "game_order_fulfillment_score",
        "robot_resource": "game_load_balance_score",
        "traffic_safety": "game_traffic_safety_score",
        "charging_resource": "game_energy_safety_score",
        "rule_compliance": "game_rule_compliance_score",
    }
    challenge_target = {
        "TrafficSafetyAgent": "RobotResourceAgent",
        "ChargingResourceAgent": "OrderPriorityAgent",
        "RuleRAGAgent": "DispatcherAgent",
        "RobotResourceAgent": "OrderPriorityAgent",
    }

    def __init__(self, message_bus: A2AMessageBus | None = None):
        self.message_bus = message_bus

    def run(
        self,
        plan: dict[str, Any],
        candidates: list[dict[str, Any]],
        opinions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute Round0 analysis, Round1 challenge, and Round2 compromise."""

        plan_id = str(plan.get("plan_id", "unknown"))
        plan_version = f"{plan_id}:v0"
        messages: list[AgentMessage] = []
        utility_by_candidate = {str(item.get("plan_id")): 0.0 for item in candidates}

        for opinion in opinions:
            if not isinstance(opinion, dict) or not opinion.get("agent_name"):
                continue
            objective = str(opinion.get("objective", ""))
            confidence = _num(opinion.get("confidence"), 0.5)
            for candidate in candidates:
                candidate_id = str(candidate.get("plan_id"))
                metrics = candidate.get("metrics", {}) if isinstance(candidate.get("metrics"), dict) else {}
                objective_score = _num(metrics.get(self.objective_metric.get(objective, "game_total_score")), 0.5)
                utility_by_candidate[candidate_id] += round((objective_score - 0.5) * confidence * 0.10, 4)
            messages.append(
                self._message(
                    opinion,
                    to_agent="JudgeAgent",
                    round_id=0,
                    plan_version=plan_version,
                    candidate_id=plan_id,
                    position=str(opinion.get("position", "suggest")),
                    argument=str(opinion.get("reason", "Specialist analysis.")),
                    utility_change=0.0,
                    message_type=_message_type(str(opinion.get("position", "suggest"))),
                )
            )

        challengers = [
            item for item in opinions
            if isinstance(item, dict) and item.get("position") in {"oppose", "suggest"}
        ]
        for opinion in challengers:
            confidence = _num(opinion.get("confidence"), 0.5)
            utility_change = round(-0.05 * confidence, 4)
            messages.append(
                self._message(
                    opinion,
                    to_agent=self.challenge_target.get(str(opinion.get("agent_name")), "DispatcherAgent"),
                    round_id=1,
                    plan_version=plan_version,
                    candidate_id=plan_id,
                    position="oppose",
                    argument=(
                        f"Challenge to {self.challenge_target.get(str(opinion.get('agent_name')), 'DispatcherAgent')}: "
                        f"{opinion.get('reason', 'objective conflict requires review')}"
                    ),
                    utility_change=utility_change,
                    message_type=MessageType.OBJECTION,
                )
            )

        recommended = self._recommended_candidate(candidates, utility_by_candidate)
        recommended_id = str(recommended.get("plan_id")) if recommended else plan_id
        for opinion in challengers:
            messages.append(
                self._message(
                    opinion,
                    to_agent="JudgeAgent",
                    round_id=2,
                    plan_version=f"{recommended_id}:v1",
                    candidate_id=recommended_id,
                    position="suggest",
                    argument=(
                        f"Compromise: evaluate {recommended_id} because it maximizes feasible soft utility "
                        "after specialist utility changes."
                    ),
                    utility_change=round(utility_by_candidate.get(recommended_id, 0.0), 4),
                    message_type=MessageType.SUGGESTION,
                )
            )

        for message in messages:
            if self.message_bus is not None:
                self.message_bus.publish(message)
        return {
            "plan_version": plan_version,
            "round_count": 3,
            "messages": to_jsonable(messages),
            "utility_change_by_candidate": {key: round(value, 4) for key, value in utility_by_candidate.items()},
            "recommended_candidate_id": recommended_id,
            "conflict_count": len(challengers),
            "status": "awaiting_judge_round_3",
        }

    def _message(
        self,
        opinion: dict[str, Any],
        to_agent: str,
        round_id: int,
        plan_version: str,
        candidate_id: str,
        position: str,
        argument: str,
        utility_change: float,
        message_type: MessageType,
    ) -> AgentMessage:
        evidence = [EvidenceReference(**item) for item in opinion.get("evidence", []) if isinstance(item, dict)]
        payload = A2AMessagePayload(
            objective=str(opinion.get("objective", "global_game_balance")),
            plan_id=candidate_id,
            position=position,
            reason=argument,
            recommendation=opinion.get("recommendation"),
            round_id=round_id,
            plan_version=plan_version,
            candidate_id=candidate_id,
            argument=argument,
            utility_change=utility_change,
            metadata={"source_opinion_id": opinion.get("opinion_id")},
        )
        return create_message(
            from_agent=str(opinion.get("agent_name")),
            to_agent=to_agent,
            message_type=message_type,
            intent=f"debate_round_{round_id}",
            payload=payload,
            evidence=evidence,
            confidence=_num(opinion.get("confidence"), 0.5),
            thread_id=f"debate:{candidate_id}",
            from_role=_role(opinion.get("role")),
            to_role=AgentRole.JUDGE if to_agent == "JudgeAgent" else None,
            metadata={"round_id": round_id, "plan_version": plan_version, "candidate_id": candidate_id},
        )

    @staticmethod
    def _recommended_candidate(
        candidates: list[dict[str, Any]],
        utility_by_candidate: dict[str, float],
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda item: (
                bool((item.get("metrics") or {}).get("hard_constraint_feasible", True)),
                _num((item.get("metrics") or {}).get("game_total_score"), _num(item.get("total_score"))),
                utility_by_candidate.get(str(item.get("plan_id")), 0.0),
            ),
        )


def _message_type(position: str) -> MessageType:
    return {
        "support": MessageType.SUPPORT,
        "oppose": MessageType.OBJECTION,
        "suggest": MessageType.SUGGESTION,
    }.get(position, MessageType.EVIDENCE)


def _role(value: Any) -> AgentRole | None:
    try:
        return AgentRole(value)
    except (TypeError, ValueError):
        return None


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default
