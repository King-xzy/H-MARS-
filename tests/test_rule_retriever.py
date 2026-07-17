"""Tests for local RuleRetriever."""

from hmars.core.models import ScheduleAssignment, SchedulePlan
from hmars.rag.rule_chunker import RuleChunker
from hmars.rag.rule_loader import RuleLoader
from hmars.rag.rule_retriever import RuleRetriever


def _retriever() -> RuleRetriever:
    document = RuleLoader("data/sample/rules.md").load_document()
    return RuleRetriever(RuleChunker().chunk_document(document))


def test_rule_retriever_finds_battery_and_traffic_rules() -> None:
    """Retriever should return sorted deterministic matches."""

    retriever = _retriever()
    battery = retriever.retrieve("low battery robot long distance")
    traffic = retriever.retrieve_by_rule_type("traffic")

    assert battery[0].chunk.rule_type == "battery"
    assert traffic
    assert traffic[0].chunk.rule_type == "traffic"
    assert battery[0].score >= battery[-1].score


def test_rule_retriever_build_query_from_plan_metrics() -> None:
    """Plan metrics should produce rule retrieval query terms."""

    plan = SchedulePlan(
        plan_id="plan-rule-query",
        strategy_name="test",
        assignments=[ScheduleAssignment(task_id="task-1", order_id="order-1", robot_id="robot-1")],
        metrics={"energy_risk_score": 3, "traffic_conflict_count": 2, "queue_for_charging_count": 1},
    )
    query = _retriever().build_query_from_plan(plan)

    assert query.plan_id == plan.plan_id
    assert "low battery" in query.query_text
    assert "traffic conflict" in query.query_text
    assert "charger queue" in query.query_text
