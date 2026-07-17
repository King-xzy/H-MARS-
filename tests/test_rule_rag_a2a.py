"""Tests for Rule RAG A2A opinion generation."""

from hmars.a2a.opinion_builder import OpinionBuilder
from hmars.core.models import SchedulePlan


def test_rule_rag_opinion_positions_and_evidence() -> None:
    """RuleRAGAgent opinion should reflect compliance metrics."""

    builder = OpinionBuilder()
    risky = SchedulePlan(
        plan_id="plan-risky",
        strategy_name="test",
        assignments=[],
        metrics={"rule_violation_count": 2, "rule_critical_violation_count": 1, "rule_compliance_score": 0.4, "rule_violation_types": ["traffic"]},
    )
    clean = SchedulePlan(
        plan_id="plan-clean",
        strategy_name="test",
        assignments=[],
        metrics={"rule_violation_count": 0, "rule_critical_violation_count": 0, "rule_compliance_score": 1.0},
    )
    risky_opinion = builder.build_rule_rag_opinion(risky)
    clean_opinion = builder.build_rule_rag_opinion(clean)
    messages = builder.opinions_to_messages([risky_opinion, clean_opinion])

    assert risky_opinion.position in {"oppose", "suggest"}
    assert clean_opinion.position == "support"
    assert risky_opinion.evidence[0].source_type == "rule_retrieval"
    assert len(messages) == 2
