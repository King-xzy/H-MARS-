"""Build structured A2A opinions and messages from scheduling evidence."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any

from hmars.a2a.evidence import evidence_from_game_summary, evidence_from_schedule_plan
from hmars.a2a.message import AgentMessage, create_message
from hmars.a2a.opinion import A2AAgentOpinion
from hmars.a2a.schemas import A2AMessagePayload, EvidenceReference
from hmars.core.enums import AgentRole, MessageType
from hmars.core.models import SchedulePlan, Task


class OpinionBuilder:
    """Construct deterministic multi-agent opinions from existing algorithm outputs."""

    def __init__(self):
        """Create an opinion builder."""

    def build_order_priority_opinion(self, plan: SchedulePlan, tasks: list[Task]) -> A2AAgentOpinion:
        """Build OrderPriorityAgent opinion from assignment and priority evidence."""

        metrics = plan.metrics
        assigned = int(metrics.get("assigned_task_count", len(plan.assignments)))
        unassigned = int(metrics.get("unassigned_task_count", max(len(tasks) - assigned, 0)))
        high_priority_tasks = [task for task in tasks if task.priority >= 4]
        assigned_task_ids = {assignment.task_id for assignment in plan.assignments}
        assigned_high_priority = sum(1 for task in high_priority_tasks if task.task_id in assigned_task_ids)
        position = "support" if assigned > 0 and unassigned == 0 else "suggest"
        weaknesses = [] if unassigned == 0 else [f"{unassigned} tasks remain unassigned or not deeply evaluated"]
        reason = (
            f"Plan {plan.plan_id} assigns {assigned} tasks and covers "
            f"{assigned_high_priority}/{len(high_priority_tasks)} high-priority tasks."
        )
        if not tasks:
            reason += " Task list was unavailable, so priority coverage uses plan metrics fallback."
        return self._opinion(
            "OrderPriorityAgent",
            AgentRole.ORDER_PRIORITY,
            plan,
            position,
            "order_priority",
            reason,
            "Keep the plan if high-priority order coverage remains stable.",
            ["assigned tasks are represented in the selected plan"] if assigned else [],
            weaknesses,
            [],
            ["assigned_task_count", "unassigned_task_count"],
            0.78 if position == "support" else 0.62,
        )

    def build_traffic_safety_opinion(self, plan: SchedulePlan) -> A2AAgentOpinion:
        """Build TrafficSafetyAgent opinion from traffic metrics."""

        metrics = plan.metrics
        conflicts = float(metrics.get("traffic_conflict_count", 0))
        severity = float(metrics.get("traffic_severity_score", 0))
        deadlocks = float(metrics.get("deadlock_risk_count", 0))
        position = "oppose" if conflicts >= 3 or severity >= 5 or deadlocks > 0 else "support"
        risks = []
        if conflicts:
            risks.append(f"{int(conflicts)} traffic conflicts")
        if deadlocks:
            risks.append(f"{int(deadlocks)} deadlock risks")
        reason = (
            f"Traffic metrics show conflict_count={conflicts}, "
            f"severity={severity}, deadlock_risk_count={deadlocks}."
        )
        return self._opinion(
            "TrafficSafetyAgent",
            AgentRole.TRAFFIC_SAFETY,
            plan,
            position,
            "traffic_safety",
            reason,
            "Require reroute or manual review if traffic risk exceeds thresholds." if position == "oppose" else "Traffic risk is acceptable.",
            ["low traffic risk"] if position == "support" else [],
            ["traffic risk exceeds safety threshold"] if position == "oppose" else [],
            risks,
            ["traffic_conflict_count", "traffic_severity_score", "deadlock_risk_count"],
            0.86,
        )

    def build_charging_resource_opinion(self, plan: SchedulePlan) -> A2AAgentOpinion:
        """Build ChargingResourceAgent opinion from energy and charging metrics."""

        metrics = plan.metrics
        energy_risk = float(metrics.get("energy_risk_score", 0))
        low_battery = int(metrics.get("energy_low_battery_robot_count", 0))
        critical = int(metrics.get("energy_critical_robot_count", 0))
        queue_count = int(metrics.get("queue_for_charging_count", 0))
        if critical or energy_risk >= 8:
            position = "oppose"
        elif low_battery or queue_count:
            position = "suggest"
        else:
            position = "support"
        risks = []
        if low_battery:
            risks.append(f"{low_battery} low-battery robots")
        if critical:
            risks.append(f"{critical} critical-battery robots")
        if queue_count:
            risks.append(f"{queue_count} robots queued for charging")
        reason = (
            f"Energy metrics show risk_score={energy_risk}, low_battery={low_battery}, "
            f"critical={critical}, queue_for_charging={queue_count}."
        )
        return self._opinion(
            "ChargingResourceAgent",
            AgentRole.CHARGING_RESOURCE,
            plan,
            position,
            "charging_resource",
            reason,
            "Prioritize charging actions before execution." if position != "support" else "No immediate charging bottleneck is detected.",
            ["charging resource risk is controlled"] if position == "support" else [],
            ["charging demand may constrain execution"] if position != "support" else [],
            risks,
            ["energy_risk_score", "energy_low_battery_robot_count", "energy_critical_robot_count", "queue_for_charging_count"],
            0.82,
        )

    def build_robot_resource_opinion(self, plan: SchedulePlan) -> A2AAgentOpinion:
        """Build RobotResourceAgent opinion from assignment distribution."""

        assignment_counts = Counter(assignment.robot_id for assignment in plan.assignments)
        max_tasks = max(assignment_counts.values(), default=0)
        robot_count = len(assignment_counts)
        position = "support" if max_tasks <= 1 else "suggest"
        reason = f"Plan uses {robot_count} robots; maximum assigned tasks per robot is {max_tasks}."
        return self._opinion(
            "RobotResourceAgent",
            AgentRole.ROBOT_RESOURCE,
            plan,
            position,
            "robot_resource",
            reason,
            "Keep robot allocation balanced." if position == "support" else "Review robot load balance before execution.",
            ["assignments are broadly balanced"] if position == "support" else [],
            ["one robot carries multiple tasks"] if position != "support" else [],
            [],
            ["assigned_task_count"],
            0.74,
            metadata={"assignment_counts": dict(assignment_counts)},
        )

    def build_rule_rag_opinion(self, plan: SchedulePlan) -> A2AAgentOpinion:
        """Build RuleRAGAgent opinion from rule compliance metrics."""

        metrics = plan.metrics
        violation_count = int(metrics.get("rule_violation_count", 0))
        critical_count = int(metrics.get("rule_critical_violation_count", 0))
        compliance = float(metrics.get("rule_compliance_score", 1.0))
        violation_types = list(metrics.get("rule_violation_types", []))
        if critical_count > 0:
            position = "oppose"
            recommendation = "replan_required"
        elif violation_count > 0:
            position = "suggest"
            recommendation = "adjust_plan"
        else:
            position = "support"
            recommendation = "accept"
        risks = [f"{critical_count} critical rule violations"] if critical_count else []
        if violation_types:
            risks.append("violation types: " + ", ".join(str(item) for item in violation_types))
        reason = (
            f"Rule RAG metrics show compliance_score={compliance:.3f}, "
            f"rule_violation_count={violation_count}, critical={critical_count}."
        )
        if violation_types:
            reason += f" Violated rule types: {', '.join(str(item) for item in violation_types)}."
        evidence = [
            EvidenceReference(
                evidence_id=f"rule_rag_plan_{plan.plan_id}",
                source_type="rule_retrieval",
                source_name="RuleRAGService",
                plan_id=plan.plan_id,
                metric_names=["rule_violation_count", "rule_critical_violation_count", "rule_compliance_score"],
                content={
                    "rule_violation_count": violation_count,
                    "rule_critical_violation_count": critical_count,
                    "rule_compliance_score": compliance,
                    "rule_violation_types": violation_types,
                },
                confidence=1.0,
            )
        ]
        return A2AAgentOpinion(
            opinion_id=str(uuid.uuid4()),
            agent_name="RuleRAGAgent",
            role=AgentRole.RULE_RAG,
            plan_id=plan.plan_id,
            position=position,
            objective="rule_compliance",
            reason=reason,
            recommendation=recommendation,
            evidence=evidence,
            confidence=0.84,
            strengths=["rule compliance score is high"] if position == "support" else [],
            weaknesses=["rule violations require adjustment"] if position != "support" else [],
            risks=risks,
            metadata={"rule_violation_types": violation_types},
        )

    def build_judge_decision_opinion(self, best_plan: SchedulePlan, game_summary: dict[str, Any]) -> A2AAgentOpinion:
        """Build JudgeAgent decision opinion from game scoring summary."""

        best_score = game_summary.get("best_score", best_plan.metrics.get("game_total_score", 0))
        best_strategy = game_summary.get("best_strategy", best_plan.strategy_name)
        reason = f"Game scoring selects {best_plan.plan_id} using strategy {best_strategy} with score {best_score}."
        evidence = [
            evidence_from_schedule_plan(best_plan, ["game_total_score", "traffic_safety_score", "energy_safety_score"]),
            evidence_from_game_summary(game_summary, best_plan.plan_id),
        ]
        return A2AAgentOpinion(
            opinion_id=str(uuid.uuid4()),
            agent_name="JudgeAgent",
            role=AgentRole.JUDGE,
            plan_id=best_plan.plan_id,
            position="decide",
            objective="global_game_balance",
            reason=reason,
            recommendation=f"Select plan {best_plan.plan_id} for downstream review.",
            evidence=evidence,
            confidence=0.9,
            strengths=["best game score among deeply evaluated plans"],
            weaknesses=[],
            risks=list(best_plan.violations),
            metadata={"game_summary": game_summary},
        )

    def opinions_to_messages(
        self,
        opinions: list[A2AAgentOpinion],
        to_agent: str = "JudgeAgent",
        thread_id: str | None = None,
    ) -> list[AgentMessage]:
        """Convert opinions into AgentMessage objects."""

        messages: list[AgentMessage] = []
        for opinion in opinions:
            message_type = _message_type_from_position(opinion.position)
            target_agent = "ReportAgent" if opinion.agent_name == to_agent else to_agent
            payload = A2AMessagePayload(
                objective=opinion.objective,
                plan_id=opinion.plan_id,
                position=opinion.position,
                reason=opinion.reason,
                recommendation=opinion.recommendation,
                risks=opinion.risks,
                strengths=opinion.strengths,
                weaknesses=opinion.weaknesses,
                metadata=opinion.metadata,
            )
            messages.append(
                create_message(
                    from_agent=opinion.agent_name,
                    to_agent=target_agent,
                    message_type=message_type,
                    intent=opinion.objective,
                    payload=payload,
                    evidence=opinion.evidence,
                    confidence=opinion.confidence,
                    thread_id=thread_id,
                    from_role=opinion.role,
                    to_role=AgentRole.JUDGE if target_agent == "JudgeAgent" else AgentRole.REPORT,
                )
            )
        return messages

    def _opinion(
        self,
        agent_name: str,
        role: AgentRole,
        plan: SchedulePlan,
        position: str,
        objective: str,
        reason: str,
        recommendation: str,
        strengths: list[str],
        weaknesses: list[str],
        risks: list[str],
        metric_names: list[str],
        confidence: float,
        metadata: dict[str, Any] | None = None,
    ) -> A2AAgentOpinion:
        return A2AAgentOpinion(
            opinion_id=str(uuid.uuid4()),
            agent_name=agent_name,
            role=role,
            plan_id=plan.plan_id,
            position=position,
            objective=objective,
            reason=reason,
            recommendation=recommendation,
            evidence=[evidence_from_schedule_plan(plan, metric_names)],
            confidence=confidence,
            strengths=strengths,
            weaknesses=weaknesses,
            risks=risks,
            metadata=metadata or {},
        )


def _message_type_from_position(position: str) -> MessageType:
    if position == "support":
        return MessageType.SUPPORT
    if position == "oppose":
        return MessageType.OBJECTION
    if position == "suggest":
        return MessageType.SUGGESTION
    if position == "decide":
        return MessageType.DECISION
    if position == "report":
        return MessageType.REPORT
    return MessageType.EVIDENCE
