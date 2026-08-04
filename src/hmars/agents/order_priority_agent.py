"""OrderPriorityAgent implementation."""

from __future__ import annotations

from collections import Counter

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import (
    apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis,
    evaluate_candidate_plans, selected_candidate,
)
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan, Task


class OrderPriorityAgent(BaseAgent):
    """Analyze order priority and fairness evidence."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("OrderPriorityAgent", AgentRole.ORDER_PRIORITY, llm_service, message_bus)

    def build_opinion(self, state):
        evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "deadline",
            tasks=state.get("tasks", []),
        )
        best_plan = SchedulePlan(**selected_candidate(state, evaluations))
        tasks = [Task(**item) for item in state.get("tasks", [])]
        opinion = self.opinion_builder.build_order_priority_opinion(best_plan, tasks)
        order_evidence = _build_order_priority_evidence(best_plan, tasks, opinion.reason)
        response = self.call_llm(
            "order_priority",
            {
                "order_evidence": order_evidence,
                "plan_metrics": {"selected_metrics": _compact_priority_metrics(best_plan.metrics), **candidate_prompt_contract(evaluations)},
            },
            response_format="json",
            metadata={"max_tokens": 1280},
        )
        analysis = self.build_llm_analysis(response, opinion.reason)
        analysis = enrich_candidate_analysis(analysis, evaluations, self.agent_name, "deadline")
        if analysis.get("llm_source") == "real_api_failed":
            analysis["position"] = "suggest"
            analysis["reason"] = (
                "真实大模型返回空内容或调用失败，本轮采用 WES 订单优先级规则作为兜底意见："
                "紧急订单、临近截止时间订单和等待时间较长订单优先处理。"
            )
            analysis["confidence"] = 0.65
            analysis["recommendations"] = ["使用 WES priority 规则继续调度，并复查失败的 LLM 响应。"]
            analysis["fallback_type"] = "algorithmic_priority_summary"
        self.record_llm_analysis(state, "order_priority_llm_analysis", analysis)
        opinion = self.apply_llm_to_opinion(opinion, analysis)
        opinion = apply_candidate_metadata(opinion, analysis)
        if analysis.get("fallback_type"):
            opinion.metadata["fallback_type"] = analysis["fallback_type"]
        return opinion


def _build_order_priority_evidence(best_plan: SchedulePlan, tasks: list[Task], template_reason: str) -> dict:
    priorities = Counter(task.priority for task in tasks)
    assigned_task_ids = {assignment.task_id for assignment in best_plan.assignments}
    fragile_count = sum(1 for task in tasks if str(task.metadata.get("order_type", "")).lower() == "fragile")
    heavy_count = sum(1 for task in tasks if str(task.metadata.get("order_type", "")).lower() == "heavy")
    urgent_count = sum(1 for task in tasks if task.priority >= 4)
    normal_count = max(0, len(tasks) - urgent_count - fragile_count - heavy_count)
    return {
        "tasks_summary": {
            "task_count": len(tasks),
            "priority_distribution": dict(priorities),
            "urgent_task_count": urgent_count,
            "fragile_task_count": fragile_count,
            "heavy_task_count": heavy_count,
            "normal_task_count": normal_count,
            "assigned_task_count": len(assigned_task_ids),
        },
        "tightest_deadline_task": _task_brief(min(tasks, key=lambda task: task.deadline, default=None)),
        "longest_waiting_task": _task_brief(
            max(tasks, key=lambda task: float(task.metadata.get("waiting_compensation", 0.0)), default=None)
        ),
        "candidate_plan_id": best_plan.plan_id,
        "strategy_name": best_plan.strategy_name,
        "wes_priority_summary": {
            "rule": "effective_priority = priority + deadline urgency + waiting compensation + type preference",
            "waiting_compensation": best_plan.metrics.get("waiting_compensation", "not_available"),
            "template_reason": template_reason,
        },
    }


def _task_brief(task: Task | None) -> dict:
    if task is None:
        return {}
    return {
        "task_id": task.task_id,
        "order_id": task.order_id,
        "priority": task.priority,
        "deadline": task.deadline,
        "order_type": task.metadata.get("order_type", "unknown"),
        "effective_priority": task.metadata.get("effective_priority"),
        "waiting_compensation": task.metadata.get("waiting_compensation"),
    }


def _compact_priority_metrics(metrics: dict) -> dict:
    keys = [
        "assigned_task_count",
        "unassigned_task_count",
        "deadline_satisfaction_score",
        "order_fulfillment_score",
        "game_total_score",
        "rule_violation_count",
        "recommended_next_step",
    ]
    return {key: metrics.get(key) for key in keys if key in metrics}
