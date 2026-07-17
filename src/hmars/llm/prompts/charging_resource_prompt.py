"""ChargingResourceAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_charging_resource_prompt() -> PromptTemplate:
    """Return ChargingResourceAgent prompt."""

    return PromptTemplate(
        name="charging_resource",
        description="Explain battery risk, charger queue, and opportunity charging.",
        system_prompt=(
            "你是 ChargingResourceAgent。只能基于电量、充电队列和机会充电 evidence 分析，"
            "不得编造电池状态。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "电量与充电证据: {charging_evidence}\n"
            "方案指标: {plan_metrics}\n"
            "请输出 JSON: agent_name, position, reason, key_findings, risks, recommendations, "
            "confidence, evidence_used。说明是否存在充电抢占、优先充电或重规划建议。"
        ),
        required_variables=["charging_evidence", "plan_metrics"],
        output_format="json",
    )
