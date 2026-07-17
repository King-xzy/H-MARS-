"""Load warehouse rule documents from local markdown files."""

from __future__ import annotations

from pathlib import Path

from hmars.rag.schemas import RuleDocument


class RuleLoader:
    """Load a local rules.md file."""

    def __init__(self, rules_path: str = "data/sample/rules.md"):
        """Create loader for a rules file."""

        self.rules_path = rules_path

    def load_document(self) -> RuleDocument:
        """Read rules.md into a RuleDocument."""

        path = Path(self.rules_path)
        if not path.exists():
            raise FileNotFoundError(f"Rules file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        title = self._infer_title(raw_text, path)
        return RuleDocument(
            document_id=path.stem,
            source_path=str(path),
            title=title,
            raw_text=raw_text,
            metadata={"file_size": path.stat().st_size, "line_count": len(raw_text.splitlines())},
        )

    def _infer_title(self, raw_text: str, path: Path) -> str:
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                return stripped.lstrip("#").strip() or path.stem
        return path.stem
