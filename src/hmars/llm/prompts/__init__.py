"""Default prompt templates for H-MARS agents."""

from hmars.llm.prompts.charging_resource_prompt import get_charging_resource_prompt
from hmars.llm.prompts.dispatcher_prompt import get_dispatcher_prompt
from hmars.llm.prompts.judge_prompt import get_judge_prompt
from hmars.llm.prompts.order_priority_prompt import get_order_priority_prompt
from hmars.llm.prompts.optimization_advisor_prompt import get_optimization_advisor_prompt
from hmars.llm.prompts.report_prompt import get_report_prompt
from hmars.llm.prompts.robot_resource_prompt import get_robot_resource_prompt
from hmars.llm.prompts.rule_rag_prompt import get_rule_rag_prompt
from hmars.llm.prompts.traffic_safety_prompt import get_traffic_safety_prompt

__all__ = [
    "get_charging_resource_prompt",
    "get_dispatcher_prompt",
    "get_judge_prompt",
    "get_order_priority_prompt",
    "get_optimization_advisor_prompt",
    "get_report_prompt",
    "get_robot_resource_prompt",
    "get_rule_rag_prompt",
    "get_traffic_safety_prompt",
]
