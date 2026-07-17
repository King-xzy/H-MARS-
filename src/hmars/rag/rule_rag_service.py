"""Unified local Rule RAG service."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from statistics import mean
from typing import Any

from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.rag.rule_checker import RuleChecker
from hmars.rag.rule_chunker import RuleChunker
from hmars.rag.rule_loader import RuleLoader
from hmars.rag.rule_retriever import RuleRetriever
from hmars.rag.schemas import RuleCheckResult, RuleChunk, RuleRAGResult


@dataclass(frozen=True)
class RuleRAGConfig:
    """Configuration for local Rule RAG."""

    rules_path: str = "data/sample/rules.md"
    top_k: int = 5
    low_battery_threshold: float = 30.0
    long_distance_threshold: float = 15.0
    enable_rule_checking: bool = True
    save_result: bool = True


class RuleRAGService:
    """Load rules, retrieve relevant chunks, and check plan compliance."""

    def __init__(self, config: RuleRAGConfig | None = None):
        """Create Rule RAG service."""

        self.config = config or RuleRAGConfig()
        self._chunks: list[RuleChunk] | None = None

    def load_rules(self) -> list[RuleChunk]:
        """Load and chunk rules from rules.md."""

        if self._chunks is None:
            document = RuleLoader(self.config.rules_path).load_document()
            self._chunks = RuleChunker().chunk_document(document)
        return list(self._chunks)

    def check_plan(self, plan: SchedulePlan, state: WarehouseState, tasks: list[Task]) -> tuple[SchedulePlan, RuleCheckResult]:
        """Check one plan and return updated plan with RuleCheckResult."""

        chunks = self.load_rules()
        retriever = RuleRetriever(chunks)
        query = retriever.build_query_from_plan(plan, tasks)
        query.top_k = self.config.top_k
        retrieved = retriever.retrieve(query)
        checker = RuleChecker(self.config.low_battery_threshold, self.config.long_distance_threshold)
        result = checker.check_plan(plan, state, tasks, retrieved) if self.config.enable_rule_checking else self._empty_result(plan, retrieved)
        return self._apply_result_to_plan(plan, result), result

    def check_plans(self, plans: list[SchedulePlan], state: WarehouseState, tasks: list[Task]) -> RuleRAGResult:
        """Check multiple plans."""

        checked: list[SchedulePlan] = []
        results: list[RuleCheckResult] = []
        for plan in plans:
            updated, result = self.check_plan(plan, state, tasks)
            checked.append(updated)
            results.append(result)
        return RuleRAGResult(checked_plans=checked, rule_check_results=results, summary=self.summarize_results(results))

    def summarize_results(self, results: list[RuleCheckResult]) -> dict[str, Any]:
        """Summarize rule checking results."""

        scores = [result.compliance_score for result in results]
        type_counts = Counter(
            violation.rule_type for result in results for violation in result.violations
        )
        best = max(results, key=lambda result: result.compliance_score, default=None)
        return {
            "checked_plan_count": len(results),
            "total_rule_violation_count": sum(result.violation_count for result in results),
            "total_critical_violation_count": sum(result.critical_violation_count for result in results),
            "average_compliance_score": round(mean(scores), 4) if scores else 0.0,
            "min_compliance_score": min(scores) if scores else 0.0,
            "max_compliance_score": max(scores) if scores else 0.0,
            "best_compliant_plan_id": best.plan_id if best else None,
            "violation_type_counts": dict(type_counts),
            "plan_details": [
                {
                    "plan_id": result.plan_id,
                    "rule_violation_count": result.violation_count,
                    "rule_critical_violation_count": result.critical_violation_count,
                    "rule_compliance_score": result.compliance_score,
                }
                for result in results
            ],
        }

    def _apply_result_to_plan(self, plan: SchedulePlan, result: RuleCheckResult) -> SchedulePlan:
        updated = deepcopy(plan)
        violation_types = sorted({violation.rule_type for violation in result.violations})
        updated.metrics.update(
            {
                "rule_retrieved_count": len(result.retrieved_rules),
                "rule_violation_count": result.violation_count,
                "rule_critical_violation_count": result.critical_violation_count,
                "rule_warning_count": result.warning_count,
                "rule_compliance_score": result.compliance_score,
                "rule_violation_types": violation_types,
            }
        )
        for violation in result.violations:
            if violation.severity in {"high", "critical"}:
                text = f"Rule violation [{violation.rule_type}/{violation.severity}]: {violation.description}"
                if text not in updated.violations:
                    updated.violations.append(text)
        updated.explanation = f"{updated.explanation} Rule RAG: {result.explanation}".strip()
        return updated

    def _empty_result(self, plan: SchedulePlan, retrieved_rules) -> RuleCheckResult:
        return RuleCheckResult(
            plan_id=plan.plan_id,
            retrieved_rules=retrieved_rules,
            violations=[],
            compliance_score=1.0,
            violation_count=0,
            critical_violation_count=0,
            warning_count=0,
            summary={"violation_type_counts": {}},
            explanation=f"Rule checking disabled for plan {plan.plan_id}.",
        )
