"""Convert rule RAG results into A2A EvidenceReference values."""

from __future__ import annotations

from hmars.a2a.schemas import EvidenceReference
from hmars.rag.schemas import RetrievedRule, RuleCheckResult, RuleViolation


def evidence_from_rule_check_result(result: RuleCheckResult) -> EvidenceReference:
    """Create rule retrieval evidence from a RuleCheckResult."""

    return EvidenceReference(
        evidence_id=f"rule_check_{result.plan_id or 'unknown'}",
        source_type="rule_retrieval",
        source_name="RuleRAGService",
        plan_id=result.plan_id,
        metric_names=["rule_violation_count", "rule_compliance_score", "rule_critical_violation_count"],
        content={
            "plan_id": result.plan_id,
            "violation_count": result.violation_count,
            "critical_violation_count": result.critical_violation_count,
            "warning_count": result.warning_count,
            "compliance_score": result.compliance_score,
            "violation_types": result.summary.get("violation_type_counts", {}),
            "explanation": result.explanation,
        },
        confidence=1.0,
    )


def evidence_from_rule_violation(violation: RuleViolation) -> EvidenceReference:
    """Create evidence from a single rule violation."""

    return EvidenceReference(
        evidence_id=f"rule_violation_{violation.violation_id}",
        source_type="rule_retrieval",
        source_name="RuleChecker",
        reference_id=violation.violation_id,
        plan_id=violation.plan_id,
        metric_names=["rule_violation_count"],
        content={
            "rule_id": violation.rule_id,
            "rule_type": violation.rule_type,
            "severity": violation.severity,
            "description": violation.description,
            "recommended_action": violation.recommended_action,
        },
        confidence=violation.confidence,
    )


def evidence_from_retrieved_rules(rules: list[RetrievedRule], plan_id: str | None = None) -> EvidenceReference:
    """Create evidence from retrieved rules."""

    return EvidenceReference(
        evidence_id=f"retrieved_rules_{plan_id or 'unknown'}",
        source_type="rule_retrieval",
        source_name="RuleRetriever",
        plan_id=plan_id,
        metric_names=["rule_retrieved_count"],
        content={
            "retrieved_count": len(rules),
            "top_rules": [
                {
                    "rule_id": rule.chunk.rule_id,
                    "rule_type": rule.chunk.rule_type,
                    "score": rule.score,
                    "matched_keywords": rule.matched_keywords,
                }
                for rule in rules[:5]
            ],
        },
        confidence=1.0,
    )
