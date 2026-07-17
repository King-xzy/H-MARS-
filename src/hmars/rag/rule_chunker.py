"""Chunk local warehouse rules into structured RuleChunk values."""

from __future__ import annotations

import re

from hmars.rag.schemas import RuleChunk, RuleDocument


class RuleChunker:
    """Split markdown rules and infer type, severity, and keywords."""

    TYPE_KEYWORDS: dict[str, list[str]] = {
        "battery": ["电量", "低电量", "battery", "low battery", "远距离", "safe battery"],
        "robot_status": ["故障", "offline", "fault", "停机"],
        "payload": ["载重", "大件", "heavy", "payload", "重量"],
        "fragile": ["易碎", "fragile", "安全路径"],
        "priority": ["紧急", "urgent", "priority", "优先级"],
        "fairness": ["等待", "fairness", "compensation", "补偿"],
        "traffic": ["窄通道", "通道", "conflict", "aisle", "堵塞"],
        "charging": ["充电", "charger", "charging", "充电桩"],
        "congestion": ["拥堵", "congestion", "成本惩罚"],
        "replanning": ["重规划", "replan", "异常", "abnormal"],
    }

    def __init__(self):
        """Create rule chunker."""

    def chunk_document(self, document: RuleDocument) -> list[RuleChunk]:
        """Split markdown bullets into RuleChunk objects."""

        title = document.title
        rule_texts = self._extract_rule_texts(document.raw_text)
        chunks: list[RuleChunk] = []
        for index, text in enumerate(rule_texts, start=1):
            rule_type = self.infer_rule_type(text)
            chunks.append(
                RuleChunk(
                    chunk_id=f"{document.document_id}_chunk_{index:03d}",
                    document_id=document.document_id,
                    rule_id=f"rule_{index:03d}",
                    title=title,
                    text=text,
                    keywords=self.extract_keywords(text),
                    rule_type=rule_type,
                    severity=self.infer_severity(text, rule_type),
                    metadata={"source_index": index},
                )
            )
        return chunks

    def infer_rule_type(self, text: str) -> str:
        """Infer rule type using bilingual keyword matching."""

        lowered = text.lower()
        for rule_type, keywords in self.TYPE_KEYWORDS.items():
            if any(keyword.lower() in lowered for keyword in keywords):
                return rule_type
        return "general"

    def infer_severity(self, text: str, rule_type: str) -> str:
        """Infer rule severity from wording and type."""

        lowered = text.lower()
        if any(token in lowered for token in ["critical", "不得", "必须", "故障", "offline", "fault"]):
            return "critical" if rule_type in {"robot_status", "replanning"} else "high"
        if any(token in lowered for token in ["重规划", "replan", "异常"]):
            return "critical"
        if rule_type in {"traffic", "battery", "payload", "charging"}:
            return "high"
        return "medium"

    def extract_keywords(self, text: str) -> list[str]:
        """Extract deterministic keywords from text."""

        lowered = text.lower()
        keywords: list[str] = []
        for candidates in self.TYPE_KEYWORDS.values():
            for keyword in candidates:
                if keyword.lower() in lowered and keyword not in keywords:
                    keywords.append(keyword)
        ascii_tokens = re.findall(r"[A-Za-z][A-Za-z_%-]*|\d+%?", text)
        for token in ascii_tokens:
            if token.lower() not in {item.lower() for item in keywords}:
                keywords.append(token.lower())
        if not keywords:
            keywords = [part for part in re.split(r"\s|，|。|、", text) if part][:3]
        return keywords or ["general"]

    def _extract_rule_texts(self, raw_text: str) -> list[str]:
        lines = raw_text.splitlines()
        bullets = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(("- ", "* ")):
                bullets.append(stripped[2:].strip())
        if bullets:
            return bullets
        return [part.strip(" -") for part in re.split(r"\n?\s*-\s+", raw_text) if part.strip(" -#")]
