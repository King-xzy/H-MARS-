"""Typed, whitelist-validated parameters connecting agents to algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field

from hmars.core.models import HmarsBaseModel


class OptimizationDirective(HmarsBaseModel):
    """Machine-executable optimization request emitted by an agent or advisor."""

    proposal_id: str | None = None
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


@dataclass(frozen=True)
class ParameterCapability:
    """Runtime capability boundary for one numerically safe parameter.

    ``ParameterValidator`` answers only whether a patch is safe to represent.
    This descriptor is intentionally separate: it records which deterministic
    component can consume the value and what kind of effect that component can
    actually produce.
    """

    consumed_by: tuple[str, ...]
    capability_type: str
    target_strategies: tuple[str, ...] = ()


PARAMETER_CAPABILITIES: dict[str, ParameterCapability] = {
    "mrta.max_tasks_per_robot": ParameterCapability(
        ("TaskAllocator.all_strategies",), "schedule_generation"
    ),
    "mrta.low_battery_threshold": ParameterCapability(
        (
            "TaskAllocator",
            "AuctionAllocator",
            "ORToolsAllocator",
            "allocation_scoring",
        ),
        "assignment_scoring",
    ),
    "mrta.global_load_penalty": ParameterCapability(
        ("TaskAllocator.game_balanced",),
        "assignment_scoring",
        ("game_balanced",),
    ),
    "mrta.local_load_penalty": ParameterCapability(
        ("TaskAllocator.game_balanced",),
        "assignment_scoring",
        ("game_balanced",),
    ),
    "mapf.max_time": ParameterCapability(
        ("PrioritizedMAPFPlanner", "TimeExpandedAStarPlanner"),
        "feasibility_search_horizon",
    ),
    "traffic.critical_conflict_threshold": ParameterCapability(
        ("TrafficService",), "risk_classification"
    ),
    "traffic.manual_review_severity_threshold": ParameterCapability(
        ("TrafficService",), "risk_classification"
    ),
    "charging.low_battery_threshold": ParameterCapability(
        ("ChargingScheduler", "BatteryModel"),
        "charging_recommendation_and_risk_classification",
    ),
    "charging.safe_battery_threshold": ParameterCapability(
        ("ChargingScheduler", "BatteryModel"),
        "charging_recommendation_and_risk_classification",
    ),
    "charging.reserve_battery": ParameterCapability(
        ("BatteryModel", "EnergyRiskAnalyzer", "HardConstraintValidator"),
        "feasibility_validation",
    ),
    **{
        f"game_scoring.{name}_weight": ParameterCapability(
            ("GameScoring",), "evaluation_preference"
        )
        for name in (
            "order_fulfillment",
            "deadline_satisfaction",
            "path_efficiency",
            "traffic_safety",
            "energy_safety",
            "charging_efficiency",
            "load_balance",
            "rule_compliance",
        )
    },
}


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


class ContextualParameterValidator:
    """Reject safe numeric patches that cannot affect the current problem.

    This validator runs *after* :class:`ParameterValidator`.  It never widens
    the whitelist or changes numeric ranges.  Instead it prevents a
    classification/validation knob from being represented as a schedule
    mutation and prevents candidate-specific parameters from being applied to
    an incumbent strategy that does not consume them.
    """

    _STRUCTURAL_EFFECT_WORDS = (
        "insert",
        "replan",
        "reroute",
        "route change",
        "path change",
        "charging action",
        "schedule charging",
        "插入",
        "重规划",
        "改道",
        "路径变更",
        "充电动作",
        "安排充电",
    )

    def apply(
        self,
        numeric_result: dict[str, Any],
        base_parameters: dict[str, float],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Filter numerically accepted rows and preserve an auditable reason."""

        context = context or {}
        parameters = dict(base_parameters)
        accepted: list[dict[str, Any]] = []
        rejected = [
            self.annotate_rejection(item, context)
            for item in numeric_result.get("rejected", [])
            if isinstance(item, dict)
        ]
        for raw in numeric_result.get("accepted", []):
            if not isinstance(raw, dict):
                continue
            row = dict(raw)
            canonical = str(row.get("canonical_parameter") or "")
            capability = PARAMETER_CAPABILITIES.get(canonical)
            if capability is None:
                rejected.append({**row, "rejected_reason": "capability_not_registered"})
                continue
            details = self._details(row, capability, context)
            row.update(details)
            reason = self._rejection_reason(row, capability, context)
            if reason:
                rejected.append(
                    {
                        **row,
                        "applicability": "rejected",
                        "rejected_reason": reason,
                    }
                )
                continue
            applied, rebase_reason = self._rebase_after_context_filter(
                row,
                canonical,
                parameters,
            )
            if rebase_reason:
                rejected.append(
                    {
                        **row,
                        "applicability": "rejected",
                        "rejected_reason": rebase_reason,
                    }
                )
                continue
            row["applicability"] = "applicable"
            row["applicability_reason"] = details.get(
                "applicability_reason", "runtime_context_verified"
            )
            parameters[canonical] = applied
            accepted.append(row)
        return {
            "parameters": parameters,
            "accepted": accepted,
            "rejected": rejected,
        }

    def annotate_rejection(
        self,
        raw: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Give any pre-context rejection the same trace vocabulary."""

        row = dict(raw)
        canonical = str(
            row.get("canonical_parameter")
            or f"{row.get('target', '')}.{row.get('parameter', '')}"
        ).strip(".")
        capability = PARAMETER_CAPABILITIES.get(canonical)
        row.setdefault("canonical_parameter", canonical or None)
        row["applicability"] = "rejected"
        row.setdefault("applicability_reason", "numeric_validation_failed")
        if capability is not None:
            row.update(
                {
                    key: value
                    for key, value in self._details(
                        row, capability, context
                    ).items()
                    if key
                    not in {
                        "applicability_reason",
                    }
                }
            )
        else:
            row.setdefault("consumed_by", [])
            row.setdefault("capability_type", None)
            row.setdefault("expected_effect_supported", False)
        return row

    def _rebase_after_context_filter(
        self,
        row: dict[str, Any],
        canonical: str,
        parameters: dict[str, float],
    ) -> tuple[float | int, str | None]:
        """Remove numeric effects contributed by earlier rejected rows."""

        spec = ParameterValidator.whitelist[canonical]
        current = float(parameters.get(canonical, spec.minimum))
        value = float(row.get("value", 0.0) or 0.0)
        operation = str(row.get("operation") or "set")
        if operation == "set":
            proposed = value
        elif operation == "increase":
            proposed = current + value
        elif operation == "decrease":
            proposed = current - value
        else:
            proposed = current * value
        if proposed < spec.minimum or proposed > spec.maximum:
            return current, (
                f"outside_safe_range_after_context_filter:"
                f"{spec.minimum}:{spec.maximum}"
            )
        applied = (
            int(round(proposed))
            if spec.integer
            else round(float(proposed), 6)
        )
        numeric_before = row.get("before")
        numeric_after = row.get("after")
        if numeric_before != current or numeric_after != applied:
            row["numeric_before_context_filter"] = numeric_before
            row["numeric_after_context_filter"] = numeric_after
        row["before"] = current
        row["after"] = applied
        if applied == current:
            return applied, "no_effect_after_context_filter"
        return applied, None

    def _details(
        self,
        row: dict[str, Any],
        capability: ParameterCapability,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        target = _target_candidate(row, context)
        strategy = str((target or {}).get("strategy_name") or "")
        return {
            "consumed_by": list(capability.consumed_by),
            "capability_type": capability.capability_type,
            "target_plan_id": (target or {}).get("plan_id")
            or _target_plan_id(row, context),
            "target_strategy": strategy or None,
            "requested_target_plan_id": _requested_target_plan_id(row),
            "execution_target_plan_id": _authoritative_target_plan_id(
                context
            ),
            "expected_effect_supported": self._expected_effect_supported(
                row, capability
            ),
            "evidence_metric_conflicts": _evidence_metric_conflicts(
                row, context
            ),
            "metric_evidence_policy": (
                "system_plan_and_quality_gate_metrics_are_authoritative"
            ),
            "applicability_reason": "runtime_context_verified",
        }

    def _rejection_reason(
        self,
        row: dict[str, Any],
        capability: ParameterCapability,
        context: dict[str, Any],
    ) -> str | None:
        requested_target = _requested_target_plan_id(row)
        execution_target = _authoritative_target_plan_id(context)
        if (
            requested_target
            and execution_target
            and requested_target != execution_target
        ):
            return (
                "directive_target_plan_mismatch:"
                f"{requested_target}->{execution_target}"
            )
        evidence_conflicts = _evidence_metric_conflicts(row, context)
        if evidence_conflicts:
            return (
                "evidence_conflict_with_authoritative_metrics:"
                + ",".join(evidence_conflicts)
            )
        candidates = _context_candidates(context)
        target = _target_candidate(row, context)
        strategy = str((target or {}).get("strategy_name") or "")
        if capability.target_strategies and strategy:
            if strategy not in capability.target_strategies:
                return f"not_consumed_by_target_strategy:{strategy}"
        elif capability.target_strategies and candidates:
            if not any(
                str(item.get("strategy_name") or "")
                in capability.target_strategies
                for item in candidates
            ):
                return "no_candidate_consumes_parameter"

        canonical = str(row.get("canonical_parameter") or "")
        metrics = _target_metrics(row, context)
        if canonical == "mapf.max_time":
            failure, observed = _observed_metric(
                metrics,
                ("path_failed_count", "terminal_egress_failed_count"),
            )
            if not observed:
                return "missing_authoritative_risk_metric:path_failure"
            if failure <= 0:
                return "risk_not_triggered:no_path_failure"
        elif canonical in {
            "traffic.critical_conflict_threshold",
            "traffic.manual_review_severity_threshold",
        }:
            conflicts, observed = _observed_metric(
                metrics,
                (
                    "traffic_conflict_count",
                    "traffic_vertex_conflict_count",
                    "traffic_edge_conflict_count",
                ),
            )
            if not observed:
                return "missing_authoritative_risk_metric:traffic_conflict"
            if conflicts <= 0:
                return "risk_not_triggered:no_traffic_conflict"
        elif canonical in {
            "mrta.low_battery_threshold",
            "charging.low_battery_threshold",
            "charging.safe_battery_threshold",
            "charging.reserve_battery",
        }:
            if not row.get("expected_effect_supported", True):
                return "capability_mismatch:validation_parameter_cannot_insert_charge"
            risk, observed = _observed_metric(
                metrics,
                (
                    "energy_infeasible_assignment_count",
                    "energy_critical_robot_count",
                    "energy_low_battery_robot_count",
                    "energy_risk_score",
                ),
            )
            if not observed:
                return "missing_authoritative_risk_metric:energy_risk"
            if risk <= 0:
                return "risk_not_triggered:no_energy_risk"
        elif canonical in {
            "mrta.global_load_penalty",
            "mrta.local_load_penalty",
        }:
            balance, observed = _first_observed_metric(
                metrics,
                ("game_load_balance_score", "load_balance_score"),
            )
            if not observed:
                return "missing_authoritative_metric:load_balance"
            if balance >= 0.98:
                return "risk_not_triggered:load_balance_sufficient"
        return None

    def _expected_effect_supported(
        self,
        row: dict[str, Any],
        capability: ParameterCapability,
    ) -> bool:
        if capability.capability_type not in {
            "risk_classification",
            "feasibility_validation",
            "charging_recommendation_and_risk_classification",
        }:
            return True
        effect = str(row.get("expected_effect") or "").lower()
        return not any(word in effect for word in self._STRUCTURAL_EFFECT_WORDS)


def _context_candidates(context: dict[str, Any]) -> list[dict[str, Any]]:
    values = context.get("candidate_plans", [])
    return [item for item in values if isinstance(item, dict)] if isinstance(values, list) else []


def _target_plan_id(row: dict[str, Any], context: dict[str, Any]) -> str:
    return _authoritative_target_plan_id(context) or _requested_target_plan_id(
        row
    )


def _authoritative_target_plan_id(context: dict[str, Any]) -> str:
    return str(
        context.get("current_plan_id")
        or context.get("target_plan_id")
        or ""
    )


def _requested_target_plan_id(row: dict[str, Any]) -> str:
    evidence = (
        row.get("evidence")
        if isinstance(row.get("evidence"), dict)
        else {}
    )
    return str(
        row.get("requested_target_plan_id")
        or evidence.get("selected_plan_id")
        or evidence.get("target_plan_id")
        or row.get("target_plan_id")
        or ""
    )


def _target_candidate(
    row: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any] | None:
    target_id = _target_plan_id(row, context)
    candidates = _context_candidates(context)
    if target_id:
        for item in candidates:
            metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
            if str(item.get("plan_id") or "") == target_id or str(
                metrics.get("base_plan_id") or ""
            ) == target_id:
                return item
    current = context.get("current_plan")
    return current if isinstance(current, dict) else None


def _target_metrics(row: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Return only system-owned metrics used for applicability decisions.

    Agent/LLM evidence is deliberately excluded.  It may explain a proposal,
    but it cannot overwrite (or substitute for) measurements produced by the
    planning pipeline and QualityGate.
    """

    target = _target_candidate(row, context)
    metrics = (
        target.get("metrics", {})
        if isinstance(target, dict) and isinstance(target.get("metrics"), dict)
        else {}
    )
    observed = context.get("observed_metrics")
    merged: dict[str, Any] = {}
    if isinstance(observed, dict):
        merged.update(observed)
    merged.update(metrics)
    return merged


def _evidence_metric_conflicts(
    row: dict[str, Any], context: dict[str, Any]
) -> list[str]:
    """List self-reported values that contradict authoritative measurements."""

    evidence = row.get("evidence")
    if not isinstance(evidence, dict):
        return []
    authoritative = _target_metrics(row, context)
    conflicts: list[str] = []
    for key, value in evidence.items():
        if key not in authoritative:
            continue
        if not _metric_values_equal(value, authoritative.get(key)):
            conflicts.append(str(key))
    return sorted(conflicts)


def _metric_values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    try:
        return abs(float(left) - float(right)) <= 1e-9
    except (TypeError, ValueError):
        return left == right


def _observed_metric(
    metrics: dict[str, Any], keys: tuple[str, ...]
) -> tuple[float, bool]:
    values = []
    for key in keys:
        if key not in metrics or metrics.get(key) is None:
            continue
        try:
            values.append(float(metrics[key]))
        except (TypeError, ValueError):
            continue
    return (max(values, default=0.0), bool(values))


def _first_observed_metric(
    metrics: dict[str, Any], keys: tuple[str, ...]
) -> tuple[float, bool]:
    for key in keys:
        if key not in metrics or metrics.get(key) is None:
            continue
        try:
            return float(metrics[key]), True
        except (TypeError, ValueError):
            continue
    return 0.0, False
