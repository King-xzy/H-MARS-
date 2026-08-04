"""TrafficSafetyAgent implementation."""

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis, evaluate_candidate_plans, selected_candidate
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan


class TrafficSafetyAgent(BaseAgent):
    """Analyze traffic safety metrics."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("TrafficSafetyAgent", AgentRole.TRAFFIC_SAFETY, llm_service, message_bus)

    def build_opinion(self, state):
        evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "traffic_safety",
            tasks=state.get("tasks", []),
        )
        best_plan = SchedulePlan(**selected_candidate(state, evaluations))
        opinion = self.opinion_builder.build_traffic_safety_opinion(best_plan)
        response = self.call_llm(
            "traffic_safety",
            {
                "traffic_evidence": {
                    "traffic_conflict_count": best_plan.metrics.get("traffic_conflict_count", 0),
                    "severity_score": best_plan.metrics.get("traffic_severity_score", 0),
                    "narrow_aisle_conflicts": best_plan.metrics.get("narrow_aisle_conflict_count", 0),
                    "deadlock_risk": best_plan.metrics.get("deadlock_risk_count", 0),
                    "congestion_hotspots": best_plan.metrics.get("congestion_hotspots", []),
                    "path_metrics": best_plan.metrics,
                    "template_reason": opinion.reason,
                },
                "plan_metrics": {"selected_metrics": best_plan.metrics, **candidate_prompt_contract(evaluations)},
            },
            response_format="json",
        )
        analysis = self.build_llm_analysis(response, opinion.reason)
        analysis = enrich_candidate_analysis(analysis, evaluations, self.agent_name, "traffic_safety")
        self.record_llm_analysis(state, "traffic_safety_llm_analysis", analysis)
        return apply_candidate_metadata(self.apply_llm_to_opinion(opinion, analysis), analysis)
