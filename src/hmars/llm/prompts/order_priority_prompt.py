"""OrderPriorityAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_order_priority_prompt() -> PromptTemplate:
    """Return OrderPriorityAgent prompt."""

    return PromptTemplate(
        name="order_priority",
        description="Explain urgent orders, deadlines, and fairness.",
        system_prompt=(
            "你是 H-MARS 的 OrderPriorityAgent。只能基于给定订单优先级摘要进行分析，"
            "不得编造订单、等待时间或算法结果。即使证据不足，也必须输出非空 JSON。"
        ),
        user_template=(
            "订单优先级摘要：{order_evidence}\n"
            "候选方案指标摘要：{plan_metrics}\n"
            "请用中文输出非空 JSON，不要输出空消息。格式如下：\n"
            "{{\n"
            '  "agent_name": "OrderPriorityAgent",\n'
            '  "position": "support/suggest/oppose",\n'
            '  "reason": "一句话说明订单优先级判断",\n'
            '  "confidence": 0.8,\n'
            '  "key_findings": [],\n'
            '  "risks": [],\n'
            '  "recommendations": [],\n'
            '  "evidence_used": []\n'
            "}}\n"
            "如果信息不足，请在 reason 中说明证据不足，但仍必须给出简短 opinion。"
        ),
        required_variables=["order_evidence", "plan_metrics"],
        output_format="json",
    )
