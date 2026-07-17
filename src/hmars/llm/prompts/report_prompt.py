"""ReportAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_report_prompt() -> PromptTemplate:
    """Return ReportAgent prompt."""

    return PromptTemplate(
        name="report",
        description="Generate dispatch report summary.",
        system_prompt=(
            "你是 ReportAgent。请基于提供的调度目标、best plan、GameScoring、RuleRAG、Traffic、Charging、"
            "A2A opinions、Judge decision、Simulation/Replan 和 LLM source 生成简洁 Markdown 报告。"
            "不得编造未提供数据。"
        ),
        user_template=(
            "最佳方案: {best_plan}\n"
            "Game/Traffic/Charging/Simulation 摘要: {game_summary}\n"
            "RuleRAG 摘要: {rule_summary}\n"
            "A2A/Judge/LLM source 摘要: {a2a_summary}\n"
            "请生成中文 Markdown 报告，包含调度结论、关键风险、规则合规、交通与电量风险、Agent 意见、后续建议。"
        ),
        required_variables=["best_plan", "game_summary", "rule_summary", "a2a_summary"],
        output_format="markdown",
    )
