"""Tests for RuleLoader and RuleChunker."""

from hmars.rag.rule_chunker import RuleChunker
from hmars.rag.rule_loader import RuleLoader


def test_rule_loader_and_chunker_load_sample_rules() -> None:
    """Sample rules.md should load and produce structured chunks."""

    document = RuleLoader("data/sample/rules.md").load_document()
    chunks = RuleChunker().chunk_document(document)

    assert document.raw_text
    assert document.metadata["line_count"] > 0
    assert len(chunks) >= 10
    assert all(chunk.rule_id for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.keywords for chunk in chunks)
    assert all(chunk.rule_type for chunk in chunks)
