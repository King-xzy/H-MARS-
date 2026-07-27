"""Traffic analysis service for H-MARS path-planned schedules."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.traffic_manager import TrafficManager
from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class TrafficAnalysisConfig:
    """Configuration for traffic safety analysis."""

    enable_narrow_aisle_check: bool = True
    enable_charger_zone_check: bool = True
    enable_deadlock_check: bool = True
    enable_congestion_pricing: bool = True
    critical_conflict_threshold: int = 3
    manual_review_severity_threshold: float = 5.0


class TrafficService:
    """Entry point for applying traffic analysis to SchedulePlans."""

    def __init__(self, config: TrafficAnalysisConfig | None = None):
        """Create the traffic service."""

        self.config = config or TrafficAnalysisConfig()

    def analyze_plan(self, plan: SchedulePlan, state: WarehouseState, tasks: list[Task]) -> SchedulePlan:
        """Analyze one path-planned SchedulePlan and return an updated plan."""

        manager = TrafficManager(state.warehouse_map)
        analysis = manager.analyze_plan(plan, state.robots, tasks, state.chargers)
        analysis["has_critical_conflict"] = (
            analysis["conflict_summary"]["conflict_count"] >= self.config.critical_conflict_threshold
            or analysis["has_critical_conflict"]
        )
        if analysis["traffic_severity_score"] >= self.config.manual_review_severity_threshold:
            if analysis["recommended_next_step"] == "accept_plan":
                analysis["recommended_next_step"] = "manual_review"
        return manager.apply_analysis_to_plan(plan, analysis)

    def analyze_plans(self, plans: list[SchedulePlan], state: WarehouseState, tasks: list[Task]) -> list[SchedulePlan]:
        """Analyze multiple path-planned plans."""

        return [self.analyze_plan(plan, state, tasks) for plan in plans]

    def summarize_traffic_plans(self, plans: list[SchedulePlan]) -> dict[str, Any]:
        """Summarize traffic-analyzed plans."""

        severities = [float(plan.metrics.get("traffic_severity_score", 0.0)) for plan in plans]
        best_plan = min(
            plans,
            key=lambda plan: (
                float(plan.metrics.get("traffic_severity_score", 0.0)),
                int(plan.metrics.get("traffic_conflict_count", 0)),
                -float(plan.total_score),
            ),
            default=None,
        )
        return {
            "plan_count": len(plans),
            "total_conflict_count": sum(int(plan.metrics.get("traffic_conflict_count", 0)) for plan in plans),
            "total_deadlock_risk_count": sum(int(plan.metrics.get("deadlock_risk_count", 0)) for plan in plans),
            "average_traffic_severity": round(mean(severities), 4) if severities else 0.0,
            "critical_plan_count": sum(bool(plan.metrics.get("has_critical_conflict", False)) for plan in plans),
            "accept_plan_count": sum(plan.metrics.get("recommended_next_step") == "accept_plan" for plan in plans),
            "replan_required_count": sum(plan.metrics.get("recommended_next_step") == "replan_required" for plan in plans),
            "manual_review_count": sum(plan.metrics.get("recommended_next_step") == "manual_review" for plan in plans),
            "best_traffic_plan_id": best_plan.plan_id if best_plan else None,
            "plan_details": [
                {
                    "plan_id": plan.plan_id,
                    "traffic_conflict_count": plan.metrics.get("traffic_conflict_count", 0),
                    "narrow_aisle_conflict_count": plan.metrics.get("traffic_narrow_aisle_conflict_count", 0),
                    "deadlock_risk_count": plan.metrics.get("deadlock_risk_count", 0),
                    "congestion_hotspot_count": plan.metrics.get("congestion_hotspot_count", 0),
                    "traffic_severity_score": plan.metrics.get("traffic_severity_score", 0.0),
                    "recommended_next_step": plan.metrics.get("recommended_next_step"),
                }
                for plan in plans
            ],
        }


def save_traffic_analysis_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save traffic analysis result as JSON and return the file path."""

    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"traffic_analysis_result_{timestamp}.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(_to_jsonable(result), file, ensure_ascii=False, indent=2)
    return str(output_path)


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    return value
