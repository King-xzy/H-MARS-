"""ReportAgent implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hmars.agents.base_agent import BaseAgent
from hmars.a2a import A2AAgentOpinion
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan
from hmars.core.output_paths import resolve_output_path
from hmars.orchestration.graph_state import append_event
from hmars.orchestration.plan_explanation import build_final_plan_explanation, save_final_plan_explanation
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


class ReportAgent(BaseAgent):
    """Generate and save final dispatch report."""

    def __init__(self, llm_service, message_bus=None, output_dir: str = "outputs/reports"):
        super().__init__("ReportAgent", AgentRole.REPORT, llm_service, message_bus)
        self.output_dir = output_dir

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        best_plan = SchedulePlan(**state["best_plan"])
        final_plan_explanation = build_final_plan_explanation(state)
        explanation_path = save_final_plan_explanation(final_plan_explanation)
        state["final_plan_explanation"] = final_plan_explanation
        state.setdefault("metadata", {})["final_plan_explanation_path"] = explanation_path
        response = self.call_llm(
            "report",
            {
                "best_plan": to_jsonable(best_plan),
                "game_summary": {
                    **state.get("game_summary", {}),
                    "traffic_summary": state.get("traffic_summary", {}),
                    "charging_summary": state.get("charging_summary", {}),
                    "simulation_summary": state.get("simulation_result", {}),
                },
                "rule_summary": state.get("rule_summary", {}),
                "a2a_summary": {
                    "user_goal": state.get("user_goal"),
                    "opinion_count": len(state.get("a2a_opinions", [])),
                    "message_count": len(state.get("a2a_messages", [])),
                    "a2a_opinions": state.get("a2a_opinions", []),
                    "judge_decision": state.get("judge_decision", {}),
                    "agent_llm_sources": state.get("agent_llm_sources", {}),
                    "candidate_plans": [
                        {
                            "plan_id": item.get("plan_id"),
                            "strategy_name": item.get("strategy_name"),
                            "metrics": item.get("metrics", {}),
                        }
                        for item in state.get("candidate_plans", [])[:12]
                        if isinstance(item, dict)
                    ],
                    "agent_contribution_report": state.get("agent_contribution_report", {}),
                },
                "optimization_summary": {
                    "plan_quality_gate": state.get("plan_quality_gate", {}),
                    "optimization_trace": state.get("optimization_trace", {}),
                    "final_plan_explanation": final_plan_explanation,
                },
            },
            response_format="markdown",
            metadata={
                "best_plan_id": best_plan.plan_id,
                "best_score": state.get("game_summary", {}).get("best_score", best_plan.metrics.get("game_total_score", 0)),
                "rule_compliance_score": best_plan.metrics.get("rule_compliance_score", "unknown"),
            },
        )
        analysis = self.build_llm_analysis(response, "ReportAgent generated dispatch report.", response_format="markdown")
        self.record_llm_analysis(state, "report_llm_analysis", analysis)
        report = response.content if response.success and response.content else self._build_deterministic_report(state, analysis)
        state["report_markdown"] = report
        report_path = self._save_report(report)
        state.setdefault("metadata", {})["report_path"] = report_path
        state["metadata"]["report_stage"] = "planning_pre_simulation"
        state["metadata"]["report_plan_id"] = best_plan.plan_id
        opinion = A2AAgentOpinion(
            opinion_id=f"report_{state.get('run_id')}",
            agent_name="ReportAgent",
            role=AgentRole.REPORT,
            plan_id=best_plan.plan_id,
            position="report",
            objective="final_report",
            reason=analysis.get("reason", "ReportAgent generated final report."),
            recommendation="review_report",
            confidence=0.8,
            metadata={"report_path": report_path, **self.llm_metadata(analysis)},
        )
        message = self.publish_opinion(opinion, to_agent="JudgeAgent")
        state.setdefault("a2a_opinions", []).append(to_jsonable(opinion))
        state.setdefault("a2a_messages", []).append(to_jsonable(message))
        return append_event(state, "report", "ReportAgent generated dispatch report.", {"report_path": report_path})

    def _save_report(self, report: str) -> str:
        target_dir = resolve_output_path(self.output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        output_path = target_dir / f"dispatch_report_{timestamp}.md"
        output_path.write_text(report, encoding="utf-8")
        return str(output_path)

    def _build_deterministic_report(self, state: dict[str, Any], analysis: dict[str, Any]) -> str:
        """Build a readable dispatch report when the LLM response is unavailable."""

        best_plan = state.get("best_plan", {}) if isinstance(state.get("best_plan"), dict) else {}
        metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
        judge = state.get("judge_decision", {}) if isinstance(state.get("judge_decision"), dict) else {}
        agent_sources = state.get("agent_llm_sources", {}) if isinstance(state.get("agent_llm_sources"), dict) else {}
        violations = best_plan.get("violations", []) if isinstance(best_plan, dict) else []
        opinions = state.get("a2a_opinions", []) if isinstance(state.get("a2a_opinions"), list) else []
        risks = []
        if metrics.get("has_critical_conflict") or int(metrics.get("traffic_conflict_count", 0) or 0) > 0:
            risks.append(f"交通冲突数={metrics.get('traffic_conflict_count', 0)}，建议复核路径和让行策略。")
        if int(metrics.get("energy_low_battery_robot_count", 0) or 0) > 0:
            risks.append(f"低电量机器人数量={metrics.get('energy_low_battery_robot_count', 0)}，建议优先充电或调整任务。")
        if int(metrics.get("rule_violation_count", 0) or 0) > 0:
            risks.append(f"规则违规数={metrics.get('rule_violation_count', 0)}，严重违规数={metrics.get('rule_critical_violation_count', 0)}。")
        if analysis.get("llm_error"):
            risks.append("报告智能体真实 LLM 调用失败，本报告由 deterministic fallback 生成。")
        recommended = judge.get("recommended_actions") or [metrics.get("recommended_next_step", "人工审核")]
        source_lines = "\n".join(f"- {agent}: {source}" for agent, source in agent_sources.items()) or "- 暂无 Agent LLM 来源记录"
        opinion_lines = "\n".join(
            f"- {item.get('agent_name')}: {item.get('position')}，建议={item.get('recommendation')}，原因={item.get('reason')}"
            for item in opinions[:12]
            if isinstance(item, dict)
        ) or "- 暂无 Agent 意见摘要"
        violation_lines = "\n".join(f"- {item}" for item in violations[:20]) or "- 未记录规则违规明细"
        risk_lines = "\n".join(f"- {item}" for item in risks) or "- 暂无关键风险"
        action_lines = "\n".join(f"- {item}" for item in recommended) if isinstance(recommended, list) else f"- {recommended}"
        effective_judge_reason = (
            judge.get("effective_selection_reason")
            or judge.get("selection_reason")
            or judge.get("reason")
            or "暂无裁决原因"
        )
        return (
            "# H-MARS 调度报告\n\n"
            "## 运行目标\n\n"
            f"{state.get('user_goal', 'Generate an optimized warehouse robot scheduling plan.')}\n\n"
            "## 报告来源\n\n"
            f"- 报告生成方式: deterministic fallback\n"
            f"- LLM 来源: {analysis.get('llm_source')}\n"
            f"- LLM 成功: {analysis.get('llm_success')}\n"
            f"- LLM 错误: {analysis.get('llm_error') or '无'}\n\n"
            "## 最佳方案\n\n"
            f"- 方案 ID: {best_plan.get('plan_id')}\n"
            f"- 策略: {best_plan.get('strategy_name')}\n"
            f"- 综合得分: {metrics.get('game_total_score', best_plan.get('total_score'))}\n"
            f"- 裁决结果: {judge.get('decision', 'unknown')}\n"
            f"- 有效裁决依据: {effective_judge_reason}\n"
            f"- 模型原始理由: {judge.get('reason', '暂无裁决原因')}\n\n"
            "## 任务完成与分配情况\n\n"
            f"- 已分配任务数: {metrics.get('assigned_task_count', len(best_plan.get('assignments', [])))}\n"
            f"- 未分配任务数: {metrics.get('unassigned_task_count', 0)}\n"
            f"- 路径规划成功数: {metrics.get('path_planned_count', '-')}\n"
            f"- 路径规划失败数: {metrics.get('path_failed_count', '-')}\n\n"
            "## Agent LLM 来源摘要\n\n"
            f"{source_lines}\n\n"
            "## Agent 意见摘要\n\n"
            f"{opinion_lines}\n\n"
            "## 交通风险\n\n"
            f"- 交通冲突数: {metrics.get('traffic_conflict_count', 0)}\n"
            f"- 交通严重度: {metrics.get('traffic_severity_score', 0)}\n"
            f"- 是否关键冲突: {metrics.get('has_critical_conflict', False)}\n\n"
            "## 充电与低电量风险\n\n"
            f"- 能耗风险分: {metrics.get('energy_risk_score', 0)}\n"
            f"- 低电量机器人数量: {metrics.get('energy_low_battery_robot_count', 0)}\n"
            f"- 充电排队数量: {metrics.get('queue_for_charging_count', 0)}\n\n"
            "## 规则违规\n\n"
            f"- 规则违规数: {metrics.get('rule_violation_count', 0)}\n"
            f"- 严重违规数: {metrics.get('rule_critical_violation_count', 0)}\n"
            f"{violation_lines}\n\n"
            "## 人工审核原因\n\n"
            f"{risk_lines}\n\n"
            "## 推荐操作\n\n"
            f"{action_lines}\n"
        )
