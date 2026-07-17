"""RuleRAGAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_rule_rag_prompt() -> PromptTemplate:
    """Return RuleRAGAgent prompt."""

    return PromptTemplate(
        name="rule_rag",
        description="Explain retrieved rules and compliance results.",
        system_prompt=(
            "你是 RuleRAGAgent。只能解释已检索规则、违规和合规分数，"
            "不得编造新规则。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "规则检查摘要: {rule_summary}\n"
            "违规列表: {violations}\n"
            "请输出 JSON: agent_name, position, reason, key_findings, risks, recommendations, "
            "confidence, evidence_used。说明是否建议 accept、accept_with_warnings、replan_required 或 manual_review。"
        ),
        required_variables=["rule_summary", "violations"],
        output_format="json",
    )
