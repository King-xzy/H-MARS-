"""Energy and charging analysis service for H-MARS plans."""

from __future__ import annotations

import json
import os
import tempfile
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from hmars.algorithms.battery_model import BatteryModel
from hmars.algorithms.charger_selection import (
    select_nearest_reachable_charger,
)
from hmars.algorithms.charging_physics import PHYSICAL_CHARGING_POLICY
from hmars.algorithms.charging_scheduler import ChargingDecision, ChargingScheduler
from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.algorithms.opportunity_charging import OpportunityChargingAdvisor
from hmars.core.enums import ChargerStatus
from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


@dataclass(frozen=True)
class ChargingAnalysisConfig:
    """Configuration for energy and charging analysis."""

    low_battery_threshold: float = 30.0
    safe_battery_threshold: float = 45.0
    critical_battery_threshold: float = 15.0
    reserve_battery: float = 10.0
    enable_opportunity_charging: bool = True
    opportunity_threshold: float = 55.0
    near_charger_distance: int = 6
    # Keep newly added model parameters after the original seven positional
    # fields.  Older callers constructed this config positionally, so inserting
    # fields above ``enable_opportunity_charging`` silently changed semantics.
    base_consumption_rate: float = 0.35
    payload_consumption_rate: float = 0.03
    turn_consumption_rate: float = 0.05
    congestion_consumption_rate: float = 0.10

    def __post_init__(self) -> None:
        """Reject unsafe or non-reproducible energy configuration values."""

        if not isinstance(self.enable_opportunity_charging, bool):
            raise ValueError("enable_opportunity_charging must be a boolean")
        bounded_names = (
            "low_battery_threshold",
            "safe_battery_threshold",
            "critical_battery_threshold",
            "reserve_battery",
            "opportunity_threshold",
        )
        for name in bounded_names:
            _require_finite_config_number(
                name,
                getattr(self, name),
                minimum=0.0,
                maximum=100.0,
            )

        _require_finite_config_number(
            "base_consumption_rate",
            self.base_consumption_rate,
            minimum=0.0,
            minimum_exclusive=True,
        )
        for name in (
            "payload_consumption_rate",
            "turn_consumption_rate",
            "congestion_consumption_rate",
        ):
            _require_finite_config_number(
                name,
                getattr(self, name),
                minimum=0.0,
            )

        if not (
            float(self.critical_battery_threshold)
            <= float(self.low_battery_threshold)
            <= float(self.safe_battery_threshold)
        ):
            raise ValueError(
                "battery thresholds must satisfy "
                "critical_battery_threshold <= low_battery_threshold "
                "<= safe_battery_threshold"
            )
        if isinstance(self.near_charger_distance, bool) or not isinstance(
            self.near_charger_distance,
            int,
        ):
            raise ValueError("near_charger_distance must be a nonnegative integer")
        if self.near_charger_distance < 0:
            raise ValueError("near_charger_distance must be a nonnegative integer")


class ChargingService:
    """Analyze energy feasibility and charging recommendations for plans."""

    def __init__(self, config: ChargingAnalysisConfig | None = None):
        """Create the charging service."""

        self.config = config or ChargingAnalysisConfig()
        self.battery_model = BatteryModel(
            base_rate=self.config.base_consumption_rate,
            payload_rate=self.config.payload_consumption_rate,
            turn_rate=self.config.turn_consumption_rate,
            congestion_rate=self.config.congestion_consumption_rate,
            low_battery_threshold=self.config.low_battery_threshold,
            safe_battery_threshold=self.config.safe_battery_threshold,
            reserve_battery=self.config.reserve_battery,
        )
        self.energy_analyzer = EnergyRiskAnalyzer(self.battery_model)
        self.scheduler = ChargingScheduler(
            low_battery_threshold=self.config.low_battery_threshold,
            safe_battery_threshold=self.config.safe_battery_threshold,
            critical_battery_threshold=self.config.critical_battery_threshold,
        )
        self.opportunity_advisor = OpportunityChargingAdvisor(
            opportunity_threshold=self.config.opportunity_threshold,
            near_charger_distance=self.config.near_charger_distance,
        )

    def analyze_plan(self, plan: SchedulePlan, state: WarehouseState, tasks: list[Task]) -> SchedulePlan:
        """Analyze one plan and write energy/charging evidence into it."""

        updated = deepcopy(plan)
        energy_analysis = self.energy_analyzer.analyze_plan(
            updated,
            state.robots,
            tasks,
            state.chargers,
            state.warehouse_map,
        )
        charging_decisions = self.scheduler.schedule_charging(state.robots, state.chargers, energy_analysis)
        assigned_robot_ids = {assignment.robot_id for assignment in updated.assignments}
        opportunity_decisions: list[ChargingDecision] = []
        if self.config.enable_opportunity_charging:
            scheduled_robot_ids = {decision.robot_id for decision in charging_decisions}
            opportunity_decisions = [
                decision
                for decision in self.opportunity_advisor.recommend(state.robots, state.chargers, assigned_robot_ids)
                if decision.robot_id not in scheduled_robot_ids
            ]
        all_decisions = charging_decisions + opportunity_decisions
        energy_action_candidate = _build_energy_action_candidate(
            updated,
            energy_analysis,
            state,
        )
        self._apply_to_plan(
            updated,
            energy_analysis,
            all_decisions,
            state,
            energy_action_candidate=energy_action_candidate,
        )
        return updated

    def analyze_plans(self, plans: list[SchedulePlan], state: WarehouseState, tasks: list[Task]) -> list[SchedulePlan]:
        """Analyze multiple plans."""

        return [self.analyze_plan(plan, state, tasks) for plan in plans]

    def summarize_charging_plans(self, plans: list[SchedulePlan]) -> dict[str, Any]:
        """Summarize energy and charging metrics across plans."""

        risk_scores = [float(plan.metrics.get("energy_risk_score", 0.0)) for plan in plans]
        best_plan = min(
            plans,
            key=lambda plan: (
                float(plan.metrics.get("energy_risk_score", 0.0)),
                int(plan.metrics.get("energy_infeasible_assignment_count", 0)),
                -float(plan.total_score),
            ),
            default=None,
        )
        return {
            "plan_count": len(plans),
            "total_energy_risk_score": round(sum(risk_scores), 4),
            "average_energy_risk_score": round(mean(risk_scores), 4) if risk_scores else 0.0,
            "total_charging_decisions": sum(int(plan.metrics.get("charging_decision_count", 0)) for plan in plans),
            "total_charge_now_count": sum(int(plan.metrics.get("charge_now_count", 0)) for plan in plans),
            "total_queue_count": sum(int(plan.metrics.get("queue_for_charging_count", 0)) for plan in plans),
            "total_opportunity_charge_count": sum(int(plan.metrics.get("opportunity_charge_count", 0)) for plan in plans),
            "high_risk_plan_count": sum(float(plan.metrics.get("energy_risk_score", 0.0)) >= 5.0 for plan in plans),
            "best_energy_plan_id": best_plan.plan_id if best_plan else None,
            "plan_details": [
                {
                    "plan_id": plan.plan_id,
                    "energy_total_consumption": plan.metrics.get("energy_total_consumption", 0.0),
                    "energy_infeasible_assignment_count": plan.metrics.get("energy_infeasible_assignment_count", 0),
                    "energy_low_battery_robot_count": plan.metrics.get("energy_low_battery_robot_count", 0),
                    "energy_critical_robot_count": plan.metrics.get("energy_critical_robot_count", 0),
                    "energy_risk_score": plan.metrics.get("energy_risk_score", 0.0),
                    "charging_decision_count": plan.metrics.get("charging_decision_count", 0),
                    "charge_now_count": plan.metrics.get("charge_now_count", 0),
                    "queue_for_charging_count": plan.metrics.get("queue_for_charging_count", 0),
                    "opportunity_charge_count": plan.metrics.get("opportunity_charge_count", 0),
                }
                for plan in plans
            ],
        }

    def _apply_to_plan(
        self,
        plan: SchedulePlan,
        energy_analysis: dict[str, Any],
        decisions: list[ChargingDecision],
        state: WarehouseState,
        *,
        energy_action_candidate: dict[str, Any] | None,
    ) -> None:
        charge_now_count = sum(decision.action == "charge_now" for decision in decisions)
        queue_count = sum(decision.action == "queue_for_charging" for decision in decisions)
        opportunity_count = sum(decision.action == "opportunity_charge" for decision in decisions)
        available_count = sum(ChargerStatus(charger.status) == ChargerStatus.AVAILABLE for charger in state.chargers)
        occupied_count = sum(ChargerStatus(charger.status) == ChargerStatus.OCCUPIED for charger in state.chargers)
        plan.metrics.update(
            {
                "energy_total_consumption": energy_analysis["total_consumption"],
                "energy_average_consumption": energy_analysis["average_consumption"],
                "energy_infeasible_assignment_count": energy_analysis["infeasible_assignment_count"],
                "energy_low_battery_robot_count": energy_analysis["low_battery_robot_count"],
                "energy_critical_robot_count": energy_analysis["critical_robot_count"],
                "energy_risk_score": energy_analysis["risk_score"],
                "energy_risk_normalized": energy_analysis["normalized_risk_score"],
                "charging_decision_count": len(decisions),
                "charge_now_count": charge_now_count,
                "queue_for_charging_count": queue_count,
                "opportunity_charge_count": opportunity_count,
                "charger_available_count": available_count,
                "charger_occupied_count": occupied_count,
                "charging_recommended_robot_ids": sorted({decision.robot_id for decision in decisions}),
                "charging_decisions": [asdict(decision) for decision in decisions],
                "energy_robot_details": energy_analysis["robot_energy_details"],
                "planning_energy_model": deepcopy(
                    energy_analysis["planning_energy_model"]
                ),
                "charging_scheduler_parameters": asdict(self.config),
                "charging_physics_policy": energy_analysis[
                    "charging_physics_policy"
                ],
                # This key is always present on newly analyzed plans.  ``None``
                # is an explicit fail-closed result and prevents downstream
                # Agents from guessing a charger from historical plan actions.
                "energy_action_candidate": energy_action_candidate,
                "energy_action_candidate_status": (
                    "selected_registered_reachable_charger"
                    if energy_action_candidate is not None
                    else "no_eligible_registered_reachable_charger"
                ),
            }
        )
        for detail in energy_analysis["high_risk_assignments"]:
            plan.violations.append(f"energy_risk:{detail['robot_id']}:{detail['task_id']}:{detail['risk_level']}")
        for warning in energy_analysis.get("warnings", []):
            plan.violations.append(f"energy_warning:{warning}")
        plan.explanation = (
            f"{plan.explanation} Energy analysis total_consumption={energy_analysis['total_consumption']:.2f}, "
            f"risk_score={energy_analysis['risk_score']:.2f}, charging_decisions={len(decisions)}, "
            f"charge_now={charge_now_count}, queue={queue_count}, opportunity={opportunity_count}."
        ).strip()


def _build_energy_action_candidate(
    plan: SchedulePlan,
    energy_analysis: dict[str, Any],
    state: WarehouseState,
) -> dict[str, Any] | None:
    """Bind one energy-risk task to its nearest physical reachable charger."""

    assignments = {
        assignment.task_id: assignment
        for assignment in plan.assignments
    }
    severity = {
        "infeasible": 0,
        "critical": 1,
        "low_battery": 2,
        "warning": 3,
    }
    details = [
        item
        for item in energy_analysis.get("robot_energy_details", [])
        if isinstance(item, dict)
        and item.get("segment_type", "task_assignment")
        == "task_assignment"
        and int(item.get("applied_planned_charging_actions", 0) or 0)
        == 0
    ]
    details.sort(
        key=lambda item: (
            severity.get(str(item.get("risk_level") or ""), 9),
            float(
                item["remaining_battery"]
                if item.get("remaining_battery") is not None
                else 101.0
            ),
            int(
                item["sequence_index"]
                if item.get("sequence_index") is not None
                else 10**9
            ),
            str(item.get("task_id") or ""),
        )
    )
    for detail in details:
        risk_level = str(detail.get("risk_level") or "")
        if risk_level not in severity and detail.get("feasible") is not False:
            continue
        task_id = str(detail.get("task_id") or "")
        robot_id = str(detail.get("robot_id") or "")
        assignment = assignments.get(task_id)
        if (
            assignment is None
            or assignment.robot_id != robot_id
            or assignment.path is None
            or not assignment.path.path
        ):
            continue
        origin = assignment.path.path[0].position
        selected = select_nearest_reachable_charger(
            origin,
            state.chargers,
            state.warehouse_map,
        )
        if selected is None:
            continue
        return {
            "task_id": task_id,
            "robot_id": robot_id,
            "charger_id": selected.charger.charger_id,
            "charging_position": selected.charger.position.model_dump(
                mode="json"
            ),
            "charge_origin": origin.model_dump(mode="json"),
            "static_path_distance": selected.path_distance,
            "selection_policy": selected.policy,
            "charging_physics_policy": PHYSICAL_CHARGING_POLICY,
            "charging_rate": float(selected.charger.charging_rate),
            "charging_rate_source": "registered_physical_charger",
            "registered": True,
            "available": True,
            "reachable": True,
            "target_battery": 90.0,
            "risk_level": risk_level or "infeasible",
            "remaining_battery": detail.get("remaining_battery"),
            "battery_before": detail.get("battery_before"),
            "sequence_index": detail.get("sequence_index"),
            "evidence_source": (
                "energy_robot_details+physical_charger_registry+static_astar"
            ),
        }
    return None


def save_charging_analysis_result(result: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    """Save charging analysis result as JSON and return the file path."""

    serialized = json.dumps(
        _to_jsonable(result),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ) + "\n"
    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    output_path = target_dir / f"charging_analysis_result_{timestamp}.json"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=target_dir,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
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


def _require_finite_config_number(
    name: str,
    value: Any,
    *,
    minimum: float,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
) -> None:
    """Validate one numeric configuration value without accepting booleans."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    if minimum_exclusive and numeric <= minimum:
        raise ValueError(f"{name} must be greater than {minimum:g}")
    if not minimum_exclusive and numeric < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{name} must be at most {maximum:g}")
