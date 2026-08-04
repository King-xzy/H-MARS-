"""RuleRAGAgent implementation."""

from hmars.agents.base_agent import BaseAgent
from hmars.agents.candidate_evaluation import apply_candidate_metadata, candidate_prompt_contract, enrich_candidate_analysis, evaluate_candidate_plans, selected_candidate
from hmars.core.enums import AgentRole
from hmars.core.models import SchedulePlan


class RuleRAGAgent(BaseAgent):
    """Analyze rule compliance metrics."""

    def __init__(self, llm_service, message_bus=None):
        super().__init__("RuleRAGAgent", AgentRole.RULE_RAG, llm_service, message_bus)

    def build_opinion(self, state):
        evaluations = evaluate_candidate_plans(
            state.get("candidate_plans", []),
            "rule_compliance",
            tasks=state.get("tasks", []),
        )
        best_plan = SchedulePlan(**selected_candidate(state, evaluations))
        opinion = self.opinion_builder.build_rule_rag_opinion(best_plan)
        rule_summary = state.get("rule_summary", {})
        response = self.call_llm(
            "rule_rag",
            {
                "rule_summary": {
                    "retrieved_rules": rule_summary.get("retrieved_rules", []),
                    "rule_violations": rule_summary.get("violations", best_plan.violations),
                    "critical_violation_count": best_plan.metrics.get("rule_critical_violation_count", 0),
                    "compliance_score": best_plan.metrics.get("rule_compliance_score", 1.0),
                    "violation_types": best_plan.metrics.get("rule_violation_types", []),
                    "recommendations": rule_summary.get("recommendations", []),
                },
                "violations": {"selected_plan_violations": best_plan.violations, **candidate_prompt_contract(evaluations)},
            },
            response_format="json",
        )
        analysis = self.build_llm_analysis(response, opinion.reason)
        analysis = enrich_candidate_analysis(analysis, evaluations, self.agent_name, "rule_compliance")
        self.record_llm_analysis(state, "rule_rag_llm_analysis", analysis)
        return apply_candidate_metadata(self.apply_llm_to_opinion(opinion, analysis), analysis)
