"""JudgeAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_judge_prompt() -> PromptTemplate:
    """Return JudgeAgent prompt requiring JSON output."""

    return PromptTemplate(
        name="judge",
        description="Produce final scheduling decision explanation.",
        system_prompt=(
            "你是 JudgeAgent。必须基于 GameScoring、RuleRAG、A2A opinions 和各 Agent LLM analysis 做最终裁决。"
            "不得编造未提供的数据，不能只看分数而忽略规则和安全风险。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "最佳方案: {best_plan}\n"
            "Game/Traffic/Charging/Simulation 摘要: {game_summary}\n"
            "RuleRAG 摘要: {rule_summary}\n"
            "候选方案摘要: {candidate_plans}\n"
            "Agent 投票摘要: {agent_votes}\n"
            "A2A 辩论论据: {debate_arguments}\n"
            "已有优化历史: {optimization_history}\n"
            "请输出 JSON 字段: decision, selected_plan_id, reason, key_strengths, key_risks, "
            "recommended_actions, optimization_directives, optimization_actions。"
            "selected_plan_id 必须来自候选列表。optimization_directives 仅保存参数型 OptimizationDirective，"
            "每项必须包含 agent、target、parameter、operation、value、reason、confidence。"
            "optimization_actions 仅保存结构型 OptimizationAction，每项必须包含 agent、action_type、"
            "target_plan_id、reason、confidence，以及该动作所需的任务、机器人或充电引用。"
            "禁止把参数指令和结构动作混入同一数组；没有建议时返回空数组。若证据不足请明确说明。"
        ),
        required_variables=[
            "best_plan", "game_summary", "rule_summary", "candidate_plans",
            "agent_votes", "debate_arguments", "optimization_history",
        ],
        output_format="json",
    )
