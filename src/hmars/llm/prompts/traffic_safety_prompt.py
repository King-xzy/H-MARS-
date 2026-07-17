"""TrafficSafetyAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_traffic_safety_prompt() -> PromptTemplate:
    """Return TrafficSafetyAgent prompt."""

    return PromptTemplate(
        name="traffic_safety",
        description="Explain traffic conflicts, congestion, and deadlock risk.",
        system_prompt=(
            "你是 TrafficSafetyAgent。只能基于交通冲突、窄通道、拥堵和死锁 evidence 分析，"
            "不得编造冲突。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "交通安全证据: {traffic_evidence}\n"
            "方案指标: {plan_metrics}\n"
            "请输出 JSON: agent_name, position, reason, key_findings, risks, recommendations, "
            "confidence, evidence_used。说明是否建议 reroute、replan 或 manual_review。"
        ),
        required_variables=["traffic_evidence", "plan_metrics"],
        output_format="json",
    )
