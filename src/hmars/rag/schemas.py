"""Schemas for local rule RAG and rule compliance checking."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from hmars.core.models import SchedulePlan


class RuleDocument(BaseModel):
    """Loaded rules document."""

    document_id: str
    source_path: str
    title: str
    raw_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuleChunk(BaseModel):
    """One structured rule chunk."""

    chunk_id: str
    document_id: str
    rule_id: str
    title: str | None = None
    text: str
    keywords: list[str] = Field(default_factory=list)
    rule_type: str | None = None
    severity: str = "medium"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuleQuery(BaseModel):
    """Rule retrieval query."""

    query_id: str
    query_text: str
    plan_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    top_k: int = 5


class RetrievedRule(BaseModel):
    """Rule chunk with retrieval score and match explanation."""

    chunk: RuleChunk
    score: float
    matched_keywords: list[str] = Field(default_factory=list)
    reason: str = ""


class RuleViolation(BaseModel):
    """Detected rule violation."""

    violation_id: str
    rule_id: str
    rule_type: str
    severity: str
    plan_id: str | None = None
    robot_id: str | None = None
    task_id: str | None = None
    description: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str
    confidence: float = 1.0


class RuleCheckResult(BaseModel):
    """Rule checking result for one plan."""

    plan_id: str | None
    retrieved_rules: list[RetrievedRule] = Field(default_factory=list)
    violations: list[RuleViolation] = Field(default_factory=list)
    compliance_score: float
    violation_count: int
    critical_violation_count: int
    warning_count: int
    summary: dict[str, Any] = Field(default_factory=dict)
    explanation: str


class RuleRAGResult(BaseModel):
    """Rule RAG result for one or more checked plans."""

    checked_plans: list[SchedulePlan] = Field(default_factory=list)
    rule_check_results: list[RuleCheckResult] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    saved_path: str | None = None
