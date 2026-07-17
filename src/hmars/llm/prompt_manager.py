"""Prompt registry for H-MARS LLM services."""

from __future__ import annotations

from hmars.llm.prompt_template import PromptTemplate
from hmars.llm.prompts import (
    get_charging_resource_prompt,
    get_dispatcher_prompt,
    get_judge_prompt,
    get_order_priority_prompt,
    get_optimization_advisor_prompt,
    get_report_prompt,
    get_robot_resource_prompt,
    get_rule_rag_prompt,
    get_traffic_safety_prompt,
)
from hmars.llm.schemas import LLMMessage


class PromptManager:
    """Register, retrieve, and render prompt templates."""

    def __init__(self):
        """Create an empty prompt manager."""

        self._templates: dict[str, PromptTemplate] = {}

    def register(self, template: PromptTemplate) -> None:
        """Register a template by name."""

        self._templates[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        """Get a prompt template by name."""

        if name not in self._templates:
            raise KeyError(f"Prompt not registered: {name}")
        return self._templates[name]

    def list_prompts(self) -> list[str]:
        """List registered prompt names."""

        return sorted(self._templates)

    def render(self, name: str, variables: dict) -> list[LLMMessage]:
        """Render a registered prompt."""

        return self.get(name).render(variables)

    @staticmethod
    def create_default() -> "PromptManager":
        """Create a manager with all default Agent prompts."""

        manager = PromptManager()
        for template in [
            get_dispatcher_prompt(),
            get_order_priority_prompt(),
            get_robot_resource_prompt(),
            get_traffic_safety_prompt(),
            get_charging_resource_prompt(),
            get_rule_rag_prompt(),
            get_judge_prompt(),
            get_report_prompt(),
            get_optimization_advisor_prompt(),
        ]:
            manager.register(template)
        return manager
