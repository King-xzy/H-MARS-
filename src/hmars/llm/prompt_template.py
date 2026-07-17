"""Simple prompt template without external prompt frameworks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hmars.llm.schemas import LLMMessage


class PromptRenderError(ValueError):
    """Raised when prompt rendering fails due to malformed templates."""


@dataclass(frozen=True)
class PromptTemplate:
    """System and user prompt template rendered with simple format variables."""

    name: str
    description: str
    system_prompt: str
    user_template: str
    required_variables: list[str] = field(default_factory=list)
    output_format: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)

    def render(self, variables: dict[str, Any]) -> list[LLMMessage]:
        """Render system and user messages."""

        missing = self.validate_variables(variables)
        if missing:
            raise ValueError(f"Missing required prompt variables for {self.name}: {', '.join(missing)}")
        safe_vars = {key: str(value) for key, value in variables.items()}
        try:
            user_content = self.user_template.format(**safe_vars)
        except KeyError as exc:
            missing_key = str(exc).strip("'")
            raise PromptRenderError(
                "模板渲染失败，疑似 JSON 示例大括号未转义。"
                f"缺失变量: {missing_key}。请将 JSON 示例中的 {{ }} 改为 {{{{ }}}}。"
            ) from exc
        except ValueError as exc:
            raise PromptRenderError(
                "模板渲染失败，疑似 JSON 示例大括号未转义或格式字符串非法。"
                "请将 JSON 示例中的 { } 改为 {{ }}。"
            ) from exc
        return [
            LLMMessage(role="system", content=self.system_prompt),
            LLMMessage(role="user", content=user_content),
        ]

    def validate_variables(self, variables: dict[str, Any]) -> list[str]:
        """Return missing required variable names."""

        return [name for name in self.required_variables if name not in variables]
