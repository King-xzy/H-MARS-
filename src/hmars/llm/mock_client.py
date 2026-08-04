"""Deterministic offline MockLLMClient."""

from __future__ import annotations

import json

from hmars.llm.base_client import BaseLLMClient
from hmars.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from hmars.utils.time_utils import utc_now_str


class MockLLMClient(BaseLLMClient):
    """Offline deterministic LLM client for tests and local workflows."""

    provider = "mock"

    def __init__(self, model: str = "mock-llm"):
        """Create mock client."""

        self.model = model

    def _generate(self, request: LLMRequest) -> LLMResponse:
        """Generate deterministic mock response from metadata and prompt text."""

        agent_name = str(request.metadata.get("agent_name", "GenericAgent"))
        if request.response_format == "json" or agent_name == "JudgeAgent":
            if agent_name == "JudgeAgent":
                payload = self._judge_json(request)
            elif agent_name == "LLMOptimizationAdvisor":
                payload = self._optimization_advisor_json(request)
            else:
                payload = self._generic_json(agent_name)
            content = json.dumps(payload, ensure_ascii=False)
        elif agent_name == "ReportAgent":
            content = self._report_markdown(request)
        elif agent_name == "RuleRAGAgent":
            content = self._rule_explanation(request)
        else:
            content = f"{agent_name}: Based on provided evidence, continue with structured review and avoid unsupported claims."
        usage = self._usage(request, content)
        return LLMResponse(
            request_id=request.request_id,
            provider=self.provider,
            model=request.model or self.model,
            content=content,
            success=True,
            usage=usage,
            raw_response={"mock": True, "agent_name": agent_name},
            metadata={"agent_name": agent_name},
            timestamp=utc_now_str(),
        )

    def _judge_json(self, request: LLMRequest) -> dict:
        best_plan_id = request.metadata.get("debate_recommended_id") or request.metadata.get("best_plan_id") or request.metadata.get("plan_id")
        best_score = float(request.metadata.get("best_score", 0) or 0)
        rule_violations = int(request.metadata.get("rule_violation_count", 0) or 0)
        critical = int(request.metadata.get("rule_critical_violation_count", 0) or 0)
        if critical > 0:
            decision = "manual_review"
        elif rule_violations > 0 or best_score < 0.5:
            decision = "accept_with_warnings"
        else:
            decision = "accept_plan"
        return {
            "decision": decision,
            "selected_plan_id": best_plan_id,
            "reason": f"Mock JudgeAgent selected {best_plan_id} with score {best_score:.4f}; rule violations={rule_violations}, critical={critical}.",
            "key_strengths": ["deterministic scoring evidence", "available A2A opinions"],
            "key_risks": [f"rule violations: {rule_violations}"] if rule_violations else [],
            "recommended_actions": ["manual_review"] if decision == "manual_review" else ["monitor_execution"],
            "optimization_directives": [],
            "optimization_actions": [],
        }

    def _generic_json(self, agent_name: str) -> dict:
        return {
            "agent_name": agent_name,
            "position": "suggest",
            "reason": f"MockLLM generated deterministic structured analysis for {agent_name} from supplied evidence.",
            "key_findings": ["structured evidence was provided"],
            "risks": [],
            "recommendations": ["continue_pipeline"],
            "confidence": 0.72,
            "evidence_used": ["prompt evidence"],
            "llm_source": "mock_fallback",
        }

    def _optimization_advisor_json(self, request: LLMRequest) -> dict:
        """Return the advisor's real structured contract in offline mode.

        Mock campaigns must remain analysis-only, but an intentionally empty
        directive set is different from a malformed response.  Returning the
        canonical schema prevents a deterministic mock run from being recorded
        as an LLM JSON failure while still proving that no executable LLM patch
        entered the optimization loop.
        """

        target_plan_id = request.metadata.get("target_plan_id")
        return {
            "advisor_source": "mock_fallback",
            "target_plan_id": target_plan_id,
            "quality_problem": "offline_mock_analysis",
            "optimization_goal": (
                "Preserve hard feasibility and expose deterministic specialist "
                "evidence without issuing an LLM-authored algorithm patch."
            ),
            "optimization_directives": [],
            "directives": [],
            "score_adjustments": [],
            "constraints": [
                {"type": "preserve_hard_feasibility", "enabled": True}
            ],
            "explanation": (
                "Offline Mock mode returned the OptimizationAdvisor schema; "
                "no executable directive was proposed."
            ),
        }

    def _report_markdown(self, request: LLMRequest) -> str:
        plan_id = request.metadata.get("best_plan_id", "unknown")
        score = request.metadata.get("best_score", 0)
        compliance = request.metadata.get("rule_compliance_score", "unknown")
        return (
            "## H-MARS 调度报告摘要\n\n"
            f"- 调度结果：已完成工具链、规则检查、A2A 协作与综合评分。\n"
            f"- 最优方案：{plan_id}，综合分数 {score}。\n"
            "- 交通风险：请参考 TrafficSafetyAgent opinion 与 traffic metrics。\n"
            "- 电量风险：请参考 ChargingResourceAgent opinion 与 energy metrics。\n"
            f"- 规则合规：合规分数 {compliance}。\n"
            "- 后续建议：进入 LangGraph 多智能体编排前保留所有结构化证据。\n"
        )

    def _rule_explanation(self, request: LLMRequest) -> str:
        return (
            "RuleRAGAgent: Rule compliance was interpreted from retrieved rules, "
            "violation counts, critical violations, and compliance score. No unsupported rule was invented."
        )

    def _usage(self, request: LLMRequest, content: str) -> LLMUsage:
        prompt_chars = sum(len(message.content) for message in request.messages)
        completion_chars = len(content)
        prompt_tokens = max(1, prompt_chars // 4)
        completion_tokens = max(1, completion_chars // 4)
        return LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost=0.0,
            metadata={"estimator": "chars_div_4"},
        )
