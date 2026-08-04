"""ChargingResourceAgent implementation."""

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis, evaluate_candidate_plans, selected_candidate
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan


class ChargingResourceAgent(BaseAgent):
    """Analyze energy and charging resource metrics."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("ChargingResourceAgent", AgentRole.CHARGING_RESOURCE, llm_service, message_bus)

    def build_opinion(self, state):
        evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "energy_safety",
            tasks=state.get("tasks", []),
        )
        best_plan = SchedulePlan(**selected_candidate(state, evaluations))
        opinion = self.opinion_builder.build_charging_resource_opinion(best_plan)
        response = self.call_llm(
            "charging_resource",
            {
                "charging_evidence": {
                    "energy_risk_score": best_plan.metrics.get("energy_risk_score", 0),
                    "low_battery_robot_count": best_plan.metrics.get("energy_low_battery_robot_count", 0),
                    "critical_robot_count": best_plan.metrics.get("energy_critical_robot_count", 0),
                    "charger_queue": best_plan.metrics.get("queue_for_charging_count", 0),
                    "opportunity_charging_recommendations": best_plan.metrics.get("opportunity_charging_recommendations", []),
                    "battery_metrics": best_plan.metrics,
                    "template_reason": opinion.reason,
                },
                "plan_metrics": {"selected_metrics": best_plan.metrics, **candidate_prompt_contract(evaluations)},
            },
            response_format="json",
        )
        analysis = self.build_llm_analysis(response, opinion.reason)
        analysis = enrich_candidate_analysis(analysis, evaluations, self.agent_name, "energy_safety")
        self.record_llm_analysis(state, "charging_resource_llm_analysis", analysis)
        return apply_candidate_metadata(self.apply_llm_to_opinion(opinion, analysis), analysis)
