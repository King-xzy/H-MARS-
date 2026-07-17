"""RobotResourceAgent prompt template."""

from hmars.llm.prompt_template import PromptTemplate


def get_robot_resource_prompt() -> PromptTemplate:
    """Return RobotResourceAgent prompt."""

    return PromptTemplate(
        name="robot_resource",
        description="Explain robot usage, load balance, and robot availability.",
        system_prompt=(
            "你是 RobotResourceAgent。只能使用机器人资源、分配分布和负载均衡 evidence，"
            "不得编造机器人状态。请使用中文输出合法 JSON。"
        ),
        user_template=(
            "机器人资源证据: {robot_evidence}\n"
            "方案摘要: {plan_summary}\n"
            "请输出 JSON: agent_name, position, reason, key_findings, risks, recommendations, "
            "confidence, evidence_used。说明是否存在负载不均衡、资源浪费或重分配建议。"
        ),
        required_variables=["robot_evidence", "plan_summary"],
        output_format="json",
    )
