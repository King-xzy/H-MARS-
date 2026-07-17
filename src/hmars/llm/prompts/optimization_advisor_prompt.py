"""LLM optimization advisor prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_optimization_advisor_prompt() -> PromptTemplate:
    """Return prompt for controlled LLM optimization directives."""

    return PromptTemplate(
        name="optimization_advisor",
        description="Generate controlled optimization directives for algorithmic re-scoring.",
        system_prompt=(
            "你是 H-MARS 的 LLMOptimizationAdvisor。你的任务是分析传统算法已经生成并校验过的调度候选方案，"
            "提出可控优化指令。你不能直接输出最终机器人路径，不能绕过 MRTA、MAPF、Traffic、Charging、RuleRAG 或 GameScoring，"
            "也不能伪造仿真结果。你必须输出 OptimizationDirective，由 ParameterValidator 白名单校验后，"
            "再进入 MRTA、MAPF、Traffic、Charging 或 GameScoring。"
        ),
        user_template=(
            "当前目标：{user_goal}\n"
            "目标方案 ID：{target_plan_id}\n"
            "质量门控结果：{quality_gate}\n"
            "当前方案指标：{plan_metrics}\n"
            "候选方案摘要：{candidate_summary}\n\n"
            "多智能体协作建议：{agent_guidance}\n\n"
            "请输出严格 JSON，且必须非空。JSON 示例：\n"
            "{{\n"
            '  "advisor_source": "real_api",\n'
            '  "target_plan_id": "{target_plan_id}",\n'
            '  "quality_problem": "traffic_risk_high",\n'
            '  "optimization_goal": "降低交通冲突并提高电量安全",\n'
            '  "optimization_directives": [\n'
            "    {{\n"
            '      "agent": "LLMOptimizationAdvisor",\n'
            '      "target": "game_scoring",\n'
            '      "parameter": "traffic_safety_weight",\n'
            '      "operation": "increase",\n'
            '      "value": 0.10,\n'
            '      "reason": "当前方案交通风险高",\n'
            '      "evidence": {{"traffic_conflict_count": 3}},\n'
            '      "confidence": 0.86,\n'
            '      "expected_effect": "让重生成与候选比较更偏向交通安全"\n'
            "    }}\n"
            "  ],\n"
            '  "directives": [\n'
            "    {{\n"
            '      "action": "increase_traffic_safety_weight",\n'
            '      "reason": "当前方案存在拥堵点和窄通道风险",\n'
            '      "expected_effect": "降低交通冲突概率",\n'
            '      "strength": 0.15\n'
            "    }}\n"
            "  ],\n"
            '  "score_adjustments": [\n'
            "    {{\n"
            '      "objective": "traffic_safety",\n'
            '      "delta": 0.10,\n'
            '      "reason": "提高交通安全权重"\n'
            "    }}\n"
            "  ],\n"
            '  "constraints": [\n'
            "    {{\"type\": \"avoid_low_battery_long_distance\", \"enabled\": true}}\n"
            "  ],\n"
            '  "explanation": "当前方案可执行但风险偏高，建议提高安全目标权重后重新排序候选方案。"\n'
            "}}\n\n"
            "要求：strength 和 delta 必须在 0 到 0.20 之间；confidence 在 0 到 1 之间。"
            "target 只能是 mrta、mapf、traffic、charging、game_scoring；operation 只能是 set、increase、decrease、multiply。"
            "不要输出未经算法校验的路径或白名单之外的系统参数。"
        ),
        required_variables=["user_goal", "target_plan_id", "quality_gate", "plan_metrics", "candidate_summary", "agent_guidance"],
        output_format="json",
    )
