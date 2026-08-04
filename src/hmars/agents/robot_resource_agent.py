"""RobotResourceAgent implementation."""

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis, evaluate_candidate_plans, selected_candidate
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan


class RobotResourceAgent(BaseAgent):
    """Analyze robot usage and load balance."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("RobotResourceAgent", AgentRole.ROBOT_RESOURCE, llm_service, message_bus)

    def build_opinion(self, state):
        evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "load_balance",
            tasks=state.get("tasks", []),
        )
        best_plan = SchedulePlan(**selected_candidate(state, evaluations))
        opinion = self.opinion_builder.build_robot_resource_opinion(best_plan)
        assignment_distribution = {}
        for assignment in best_plan.assignments:
            assignment_distribution[assignment.robot_id] = assignment_distribution.get(assignment.robot_id, 0) + 1
        response = self.call_llm(
            "robot_resource",
            {
                "robot_evidence": {
                    "robot_count": len(assignment_distribution),
                    "active_robot_count": len([count for count in assignment_distribution.values() if count > 0]),
                    "idle_robot_count": best_plan.metrics.get("idle_robot_count", "not_available"),
                    "assignment_distribution": assignment_distribution,
                    "load_balance_metrics": best_plan.metrics.get("load_balance", best_plan.metrics),
                    "fault_robots": best_plan.metrics.get("fault_robot_ids", []),
                    "template_reason": opinion.reason,
                },
                "plan_summary": {"selected_metrics": best_plan.metrics, **candidate_prompt_contract(evaluations)},
            },
            response_format="json",
        )
        analysis = self.build_llm_analysis(response, opinion.reason)
        analysis = enrich_candidate_analysis(analysis, evaluations, self.agent_name, "load_balance")
        self.record_llm_analysis(state, "robot_resource_llm_analysis", analysis)
        return apply_candidate_metadata(self.apply_llm_to_opinion(opinion, analysis), analysis)
