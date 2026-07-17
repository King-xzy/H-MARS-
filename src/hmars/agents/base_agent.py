"""Base class for H-MARS LangGraph agents."""

from __future__ import annotations

from typing import Any

from hmars.a2a import A2AAgentOpinion, A2AMessageBus, AgentMessage, OpinionBuilder
from hmars.core.enums import AgentRole
from hmars.llm import AgentLLMService
from hmars.llm.schemas import LLMResponse
from hmars.llm.structured_output import parse_json_response
from hmars.orchestration.graph_state import append_event
from hmars.rag.serialization import to_jsonable


class BaseAgent:
    """Base agent with common LLM and A2A helpers."""

    def __init__(
        self,
        agent_name: str,
        role: AgentRole,
        llm_service: AgentLLMService,
        message_bus: A2AMessageBus | None = None,
    ):
        """Create an agent."""

        self.agent_name = agent_name
        self.role = role
        self.llm_service = llm_service
        self.message_bus = message_bus or A2AMessageBus()
        self.opinion_builder = OpinionBuilder()

    def build_opinion(self, state: dict[str, Any]) -> A2AAgentOpinion:
        """Build an opinion from graph state; subclasses override."""

        raise NotImplementedError(f"{self.agent_name} must implement build_opinion or run")

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Default agent run publishes one opinion."""

        opinion = self.build_opinion(state)
        message = self.publish_opinion(opinion)
        state.setdefault("a2a_opinions", []).append(to_jsonable(opinion))
        state.setdefault("a2a_messages", []).append(to_jsonable(message))
        return append_event(state, self.agent_name, f"{self.agent_name} published opinion.", {"position": opinion.position})

    def call_llm(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        response_format: str = "text",
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call LLM through AgentLLMService only."""

        base_metadata = {
            "agent_name": self.agent_name,
            "agent_role": self.role.value if hasattr(self.role, "value") else str(self.role),
            "llm_required": True,
            "source": "langgraph_agent",
        }
        base_metadata.update(metadata or {})
        return self.llm_service.run_prompt(
            prompt_name,
            _compact_llm_variables(variables),
            response_format=response_format,
            metadata=base_metadata,
        )

    def build_llm_analysis(self, response: LLMResponse, fallback_reason: str, response_format: str = "json") -> dict[str, Any]:
        """Build a structured LLM analysis object from an LLM response."""

        parsed_data: dict[str, Any] = {}
        if response.success and response.content and response_format == "json":
            parsed = parse_json_response(response.content)
            parsed_data = parsed.data if parsed.success and parsed.data else {}
        elif response.success and response.content:
            parsed_data = {"reason": response.content}
        source = self._llm_source(response)
        reason = str(parsed_data.get("reason") or parsed_data.get("summary") or response.content or fallback_reason)
        analysis = {
            "agent_name": self.agent_name,
            "position": parsed_data.get("position"),
            "reason": reason,
            "key_findings": parsed_data.get("key_findings", []),
            "risks": parsed_data.get("risks", []),
            "recommendations": parsed_data.get("recommendations", parsed_data.get("recommended_actions", [])),
            "confidence": parsed_data.get("confidence", 0.0),
            "evidence_used": parsed_data.get("evidence_used", []),
            "llm_provider": response.provider,
            "llm_model": response.model,
            "llm_success": response.success,
            "llm_source": source,
            "llm_error": response.error,
            "raw": parsed_data or {"content": response.content},
        }
        if not analysis["position"]:
            analysis["position"] = parsed_data.get("decision") or "suggest"
        return to_jsonable(analysis)

    def record_llm_analysis(self, state: dict[str, Any], field_name: str, analysis: dict[str, Any]) -> None:
        """Write LLM analysis and source into graph state."""

        state[field_name] = to_jsonable(analysis)
        state.setdefault("agent_llm_sources", {})[self.agent_name] = str(analysis.get("llm_source", "unknown"))

    def apply_llm_to_opinion(self, opinion: A2AAgentOpinion, analysis: dict[str, Any]) -> A2AAgentOpinion:
        """Attach LLM metadata and preferred reason to an opinion."""

        if analysis.get("reason"):
            opinion.reason = str(analysis["reason"])
        if isinstance(analysis.get("risks"), list) and analysis["risks"]:
            opinion.risks = [str(item) for item in analysis["risks"]]
        recommendations = analysis.get("recommendations")
        if isinstance(recommendations, list) and recommendations:
            opinion.recommendation = str(recommendations[0])
        elif isinstance(recommendations, str):
            opinion.recommendation = recommendations
        opinion.metadata.update(self.llm_metadata(analysis))
        opinion.metadata["llm_analysis"] = analysis
        opinion.metadata.update(_optimization_signal(opinion, analysis))
        return opinion

    def llm_metadata(self, analysis: dict[str, Any]) -> dict[str, Any]:
        """Return compact LLM metadata for opinions and payloads."""

        return {
            "llm_used": True,
            "llm_provider": analysis.get("llm_provider"),
            "llm_model": analysis.get("llm_model"),
            "llm_source": analysis.get("llm_source"),
            "llm_success": bool(analysis.get("llm_success")),
            "llm_error": analysis.get("llm_error"),
        }

    def _llm_source(self, response: LLMResponse) -> str:
        if response.provider == "mock":
            if response.metadata.get("fallback_from_provider"):
                if response.metadata.get("fallback_reason") == "fast_mode_noncritical_prompt":
                    return "fast_local"
                return "mock_fallback"
            # Keep the legacy per-agent value for API compatibility. The graph
            # runner refines it to mock_local when the run explicitly selected
            # Mock mode.
            return "mock_fallback"
        if response.provider == "openai_compatible" and response.success:
            return "real_api"
        if response.provider == "openai_compatible":
            return "real_api_failed"
        if response.success:
            return response.provider
        return f"{response.provider}_failed"

    def publish_opinion(
        self,
        opinion: A2AAgentOpinion,
        to_agent: str = "JudgeAgent",
        thread_id: str | None = None,
    ) -> AgentMessage:
        """Publish one opinion as an A2A message."""

        message = self.opinion_builder.opinions_to_messages([opinion], to_agent=to_agent, thread_id=thread_id)[0]
        self.message_bus.publish(message)
        return message


def _compact_llm_variables(variables: dict[str, Any]) -> dict[str, Any]:
    """Return prompt variables capped for stable real API calls."""

    return {key: _compact_llm_value(value) for key, value in variables.items()}


def _compact_llm_value(value: Any, depth: int = 0) -> Any:
    """Recursively compact large evidence objects before prompt rendering."""

    if depth > 5:
        return _preview(value, 500)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    value = to_jsonable(value)
    if isinstance(value, str):
        return value if len(value) <= 1600 else value[:1600] + f"...<truncated {len(value) - 1600} chars>"
    if isinstance(value, int | float | bool) or value is None:
        return value
    if isinstance(value, list | tuple):
        limit = 12
        items = [_compact_llm_value(item, depth + 1) for item in list(value)[:limit]]
        if len(value) > limit:
            items.append({"truncated_count": len(value) - limit})
        return items
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        priority_keys = [
            "plan_id",
            "strategy_name",
            "best_plan_id",
            "best_score",
            "game_total_score",
            "final_score",
            "rule_compliance_score",
            "rule_violation_count",
            "rule_critical_violation_count",
            "traffic_conflict_count",
            "traffic_severity_score",
            "has_critical_conflict",
            "energy_risk_score",
            "energy_low_battery_robot_count",
            "completion_rate",
            "total_replan_count",
            "recommended_next_step",
            "reason",
            "decision",
            "position",
            "recommendation",
            "llm_source",
            "llm_success",
            "llm_error",
        ]
        for key in priority_keys:
            if key in value:
                result[str(key)] = _compact_llm_value(value[key], depth + 1)
        remaining = [(key, item) for key, item in value.items() if str(key) not in result]
        limit = 45
        for key, item in remaining[:limit]:
            result[str(key)] = _compact_llm_value(item, depth + 1)
        if len(remaining) > limit:
            result["_truncated_key_count"] = len(remaining) - limit
        return result
    return _preview(value, 800)


def _preview(value: Any, max_chars: int) -> str:
    text = str(value)
    return text if len(text) <= max_chars else text[:max_chars] + f"...<truncated {len(text) - max_chars} chars>"


def _optimization_signal(opinion: A2AAgentOpinion, analysis: dict[str, Any]) -> dict[str, Any]:
    """Derive a bounded optimization signal without pretending it came directly from the LLM."""

    mapping = {
        "order_priority": ("order_fulfillment", "increase_order_fulfillment_capacity", ["TrafficSafetyAgent", "ChargingResourceAgent"]),
        "robot_resource": ("load_balance", "rerun_assignment_with_load_balance", ["OrderPriorityAgent"]),
        "traffic_safety": ("traffic_safety", "increase_traffic_safety_weight", ["OrderPriorityAgent"]),
        "charging_resource": ("energy_safety", "penalize_low_battery_long_distance_assignment", ["OrderPriorityAgent"]),
        "rule_compliance": ("rule_compliance", "increase_rule_compliance_weight", ["TrafficSafetyAgent", "OrderPriorityAgent"]),
    }
    if opinion.objective not in mapping:
        return {}
    objective, action, conflicts = mapping[opinion.objective]
    confidence = max(0.0, min(float(opinion.confidence or analysis.get("confidence", 0.6)), 1.0))
    position = str(opinion.position)
    direction = -1.0 if position in {"oppose", "warning", "suggest"} else 1.0
    adjustment = round(max(-0.10, min(0.10, direction * max(0.02, confidence * 0.08))), 4)
    recommendations = analysis.get("recommendations")
    suggestion = recommendations[0] if isinstance(recommendations, list) and recommendations else opinion.recommendation
    return {
        "optimization_signal_source": "derived_from_agent_output",
        "optimization_objective": objective,
        "score_adjustment": adjustment,
        "optimization_action": action,
        "optimization_suggestion": suggestion or opinion.reason,
        "conflicts_with": conflicts,
        "suggestion_adoption": "pending",
    }
