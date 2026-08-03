"""Typed, whitelist-validated parameters connecting agents to algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field

from hmars.core.models import HmarsBaseModel


class OptimizationDirective(HmarsBaseModel):
    """Machine-executable optimization request emitted by an agent or advisor."""

    agent: str
    target: Literal["mrta", "mapf", "traffic", "charging", "game_scoring"]
    parameter: str
    operation: Literal["set", "increase", "decrease", "multiply"]
    value: float
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    expected_effect: str = ""


@dataclass(frozen=True)
class ParameterSpec:
    """Allowed parameter type and safe numeric range."""

    minimum: float
    maximum: float
    integer: bool = False


class ParameterValidator:
    """Reject arbitrary LLM configuration changes and apply safe patches."""

    whitelist = {
        "mrta.max_tasks_per_robot": ParameterSpec(1, 20, True),
        "mrta.low_battery_threshold": ParameterSpec(5, 60),
        "mrta.global_load_penalty": ParameterSpec(0, 0.20),
        "mrta.local_load_penalty": ParameterSpec(0, 0.20),
        "mapf.max_time": ParameterSpec(50, 1200, True),
        "traffic.critical_conflict_threshold": ParameterSpec(0, 20, True),
        "traffic.manual_review_severity_threshold": ParameterSpec(0, 100),
        "charging.low_battery_threshold": ParameterSpec(5, 60),
        "charging.safe_battery_threshold": ParameterSpec(10, 90),
        "charging.reserve_battery": ParameterSpec(5, 40),
        "game_scoring.order_fulfillment_weight": ParameterSpec(0, 1),
        "game_scoring.deadline_satisfaction_weight": ParameterSpec(0, 1),
        "game_scoring.path_efficiency_weight": ParameterSpec(0, 1),
        "game_scoring.traffic_safety_weight": ParameterSpec(0, 1),
        "game_scoring.energy_safety_weight": ParameterSpec(0, 1),
        "game_scoring.charging_efficiency_weight": ParameterSpec(0, 1),
        "game_scoring.load_balance_weight": ParameterSpec(0, 1),
        "game_scoring.rule_compliance_weight": ParameterSpec(0, 1),
    }

    def apply(
        self,
        directives: list[OptimizationDirective],
        parameters: dict[str, float],
    ) -> dict[str, Any]:
        """Apply accepted directives to a flat parameter map with audit rows."""

        patched = dict(parameters)
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for directive in directives:
            canonical = f"{directive.target}.{directive.parameter}"
            spec = self.whitelist.get(canonical)
            if spec is None:
                rejected.append({**directive.model_dump(mode="json"), "rejected_reason": "parameter_not_whitelisted"})
                continue
            current = float(patched.get(canonical, spec.minimum))
            if directive.operation == "set":
                proposed = directive.value
            elif directive.operation == "increase":
                proposed = current + directive.value
            elif directive.operation == "decrease":
                proposed = current - directive.value
            else:
                proposed = current * directive.value
            if proposed < spec.minimum or proposed > spec.maximum:
                rejected.append(
                    {
                        **directive.model_dump(mode="json"),
                        "current_value": current,
                        "proposed_value": proposed,
                        "rejected_reason": f"outside_safe_range:{spec.minimum}:{spec.maximum}",
                    }
                )
                continue
            applied = int(round(proposed)) if spec.integer else round(float(proposed), 6)
            if applied == current:
                rejected.append(
                    {
                        **directive.model_dump(mode="json"),
                        "canonical_parameter": canonical,
                        "current_value": current,
                        "proposed_value": proposed,
                        "applied_value": applied,
                        "rejected_reason": "no_effect",
                    }
                )
                continue
            patched[canonical] = applied
            accepted.append(
                {
                    **directive.model_dump(mode="json"),
                    "canonical_parameter": canonical,
                    "before": current,
                    "after": applied,
                }
            )
        return {"parameters": patched, "accepted": accepted, "rejected": rejected}
