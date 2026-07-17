"""Deterministic local rule retriever."""

from __future__ import annotations

import re
import uuid
from typing import Any

from hmars.core.models import SchedulePlan, Task
from hmars.rag.schemas import RetrievedRule, RuleChunk, RuleQuery


class RuleRetriever:
    """Retrieve rule chunks with keyword and token overlap."""

    def __init__(self, chunks: list[RuleChunk]):
        """Create retriever over local chunks."""

        self.chunks = chunks

    def retrieve(self, query: RuleQuery | str, top_k: int = 5) -> list[RetrievedRule]:
        """Retrieve top-k rules for a query."""

        query_model = query if isinstance(query, RuleQuery) else RuleQuery(query_id=str(uuid.uuid4()), query_text=query, top_k=top_k)
        limit = query_model.top_k or top_k
        query_tokens = _tokens(query_model.query_text)
        results = [self._score_chunk(chunk, query_tokens, query_model.query_text) for chunk in self.chunks]
        return sorted(results, key=lambda item: (-item.score, item.chunk.rule_id))[:limit]

    def retrieve_by_rule_type(self, rule_type: str, top_k: int = 5) -> list[RetrievedRule]:
        """Retrieve rules by inferred rule type."""

        matches = [chunk for chunk in self.chunks if chunk.rule_type == rule_type]
        if not matches:
            matches = self.chunks
        return [
            RetrievedRule(
                chunk=chunk,
                score=1.0 if chunk.rule_type == rule_type else 0.1,
                matched_keywords=[rule_type] if chunk.rule_type == rule_type else [],
                reason=f"Matched rule_type={rule_type}" if chunk.rule_type == rule_type else "Weak fallback match.",
            )
            for chunk in matches[:top_k]
        ]

    def build_query_from_plan(self, plan: SchedulePlan, tasks: list[Task] | None = None) -> RuleQuery:
        """Build deterministic rule query text from plan metrics and task metadata."""

        metrics = plan.metrics
        terms: list[str] = ["schedule plan", plan.strategy_name]
        if float(metrics.get("energy_risk_score", 0)) > 0 or int(metrics.get("energy_low_battery_robot_count", 0)) > 0:
            terms.extend(["low battery", "energy risk"])
        if float(metrics.get("traffic_conflict_count", 0)) > 0 or float(metrics.get("traffic_severity_score", 0)) > 0:
            terms.extend(["traffic conflict", "narrow aisle", "congestion"])
        if int(metrics.get("queue_for_charging_count", 0)) > 0:
            terms.extend(["charger queue", "charging priority"])
        if str(metrics.get("recommended_next_step", "")) in {"replan_required", "manual_review"}:
            terms.extend(["replan required", "manual review"])
        for task in tasks or []:
            order_type = str(task.metadata.get("order_type", "")).lower()
            if task.priority >= 4 or order_type == "urgent":
                terms.append("urgent order priority")
            if order_type == "fragile":
                terms.append("fragile safe path")
            if task.required_payload >= 20:
                terms.append("heavy payload")
        return RuleQuery(
            query_id=str(uuid.uuid4()),
            query_text=" ".join(terms),
            plan_id=plan.plan_id,
            context={"metrics": metrics},
            top_k=5,
        )

    def _score_chunk(self, chunk: RuleChunk, query_tokens: set[str], query_text: str) -> RetrievedRule:
        chunk_tokens = _tokens(chunk.text) | {keyword.lower() for keyword in chunk.keywords}
        matched = sorted(query_tokens & chunk_tokens)
        type_boost = 0.0
        if chunk.rule_type and chunk.rule_type.replace("_", " ") in query_text.lower():
            type_boost = 0.25
        score = len(matched) / max(len(query_tokens), 1) + type_boost
        keyword_matches = [keyword for keyword in chunk.keywords if keyword.lower() in query_text.lower()]
        if not keyword_matches and chunk.rule_type and chunk.rule_type in query_text.lower():
            keyword_matches = [chunk.rule_type]
        if not keyword_matches and chunk.rule_type and score > 0:
            keyword_matches = [chunk.rule_type]
        score += min(len(keyword_matches) * 0.12, 0.4)
        score = round(score, 4)
        matched_terms = matched or keyword_matches
        reason = (
            f"Matched rule_type={chunk.rule_type}; keywords={', '.join(matched_terms)}"
            if score > 0
            else "Weak fallback match; no direct keyword overlap."
        )
        return RetrievedRule(chunk=chunk, score=score, matched_keywords=matched_terms, reason=reason)


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-z][A-Za-z_%-]*|\d+%?|[\u4e00-\u9fff]{2,}", text)}
