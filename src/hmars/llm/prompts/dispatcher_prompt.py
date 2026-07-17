"""DispatcherAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_dispatcher_prompt() -> PromptTemplate:
    """Return DispatcherAgent prompt."""

    return PromptTemplate(
        name="dispatcher",
        description="Explain scheduling workflow focus from tool-chain evidence.",
        system_prompt=(
            "你是 DispatcherAgent。只能基于输入 evidence 分析调度流程，不得编造未提供的数据，"
            "不能替代底层算法计算。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "用户目标: {objective}\n"
            "工具链与仓库证据: {tool_chain_summary}\n"
            "请输出 JSON: agent_name, position, reason, key_findings, risks, recommendations, "
            "confidence, evidence_used。说明本轮调度重点是否偏向 deadline、traffic、energy 或 rule_compliance。"
        ),
        required_variables=["objective", "tool_chain_summary"],
        output_format="json",
    )
