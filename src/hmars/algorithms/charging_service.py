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
from hmars.algorithms.charger_selection import rank_reachable_chargers
from hmars.algorithms.charging_physics import PHYSICAL_CHARGING_POLICY
from hmars.algorithms.charging_scheduler import ChargingDecision, ChargingScheduler
from hmars.algorithms.energy_risk import EnergyRiskAnalyzer
from hmars.algorithms.opportunity_charging import OpportunityChargingAdvisor
from hmars.core.enums import ChargerStatus
from hmars.core.models import SchedulePlan, Task, WarehouseState
from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


DEFAULT_MOVEMENT_ENERGY_RATE_PER_EDGE = 0.2


@dataclass(frozen=True, slots=True)
class EnergyActionCandidateSelection:
    """Auditable result of preemptive charge-anchor selection."""

    candidate: dict[str, Any] | None
    status: str
    evidence: dict[str, Any]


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
        energy_action_selection = _select_energy_action_candidate(
            updated,
            energy_analysis,
            state,
        )
        self._apply_to_plan(
            updated,
            energy_analysis,
            all_decisions,
            state,
            energy_action_selection=energy_action_selection,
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
        energy_action_selection: EnergyActionCandidateSelection,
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
                "energy_action_candidate": (
                    energy_action_selection.candidate
                ),
                "energy_action_candidate_status": (
                    energy_action_selection.status
                ),
                "energy_action_candidate_evidence": deepcopy(
                    energy_action_selection.evidence
                ),
                "energy_action_candidate_rejection_reasons": list(
                    energy_action_selection.evidence.get(
                        "rejection_reasons",
                        [],
                    )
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
    """Return the compatible candidate payload from the audited selection."""

    return _select_energy_action_candidate(
        plan,
        energy_analysis,
        state,
    ).candidate


def _select_energy_action_candidate(
    plan: SchedulePlan,
    energy_analysis: dict[str, Any],
    state: WarehouseState,
) -> EnergyActionCandidateSelection:
    """Select the first *intervenable* energy risk, never the worst late one.

    For each robot, the first task crossing an energy-risk threshold is chosen
    on the authoritative service-start/planned-time axis.  A candidate is
    emitted only when the robot has a finite, nonnegative pre-task battery and
    can physically *and energetically* reach a registered available charger.
    Spatial A* reachability and energy reachability are recorded separately so
    downstream Agents cannot infer or guess a charger from unrelated actions.
    """

    assignments = {
        assignment.task_id: assignment
        for assignment in plan.assignments
    }
    risk_levels = {"infeasible", "critical", "low_battery", "warning"}
    movement_rate, movement_rate_source, rate_error = (
        _resolve_movement_energy_rate(plan)
    )
    base_evidence: dict[str, Any] = {
        "selection_policy": (
            "earliest_per_robot_threshold_crossing_then_earliest_plan_time_v1"
        ),
        "movement_energy_rate_per_edge": movement_rate,
        "movement_energy_rate_source": movement_rate_source,
        "battery_unit": "percentage_points",
        "distance_unit": "grid_edges",
        "spatial_reachability_model": "registered_available_static_astar",
        "energy_reachability_rule": (
            "battery_before >= static_path_distance * "
            "movement_energy_rate_per_edge"
        ),
        "anchor_evaluations": [],
        "rejection_reasons": [],
    }
    if rate_error is not None or movement_rate is None:
        base_evidence["rejection_reasons"] = [
            rate_error or "movement_energy_rate_unresolved"
        ]
        return EnergyActionCandidateSelection(
            candidate=None,
            status="invalid_movement_energy_rate",
            evidence=base_evidence,
        )

    details = [
        item
        for item in energy_analysis.get("robot_energy_details", [])
        if isinstance(item, dict)
        and item.get("segment_type", "task_assignment")
        == "task_assignment"
        and int(item.get("applied_planned_charging_actions", 0) or 0)
        == 0
        and (
            str(item.get("risk_level") or "") in risk_levels
            or item.get("feasible") is False
        )
    ]
    first_crossing_by_robot: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    malformed_detail_count = 0
    for detail in details:
        task_id = str(detail.get("task_id") or "")
        robot_id = str(detail.get("robot_id") or "")
        assignment = assignments.get(task_id)
        if not task_id or not robot_id or assignment is None:
            malformed_detail_count += 1
            continue
        if assignment.robot_id != robot_id:
            malformed_detail_count += 1
            continue
        anchor_key, anchor_time, anchor_time_source = _risk_anchor_time(
            detail,
            assignment.planned_start_time,
        )
        timed_detail = dict(detail)
        timed_detail["_anchor_time"] = anchor_time
        timed_detail["_anchor_time_source"] = anchor_time_source
        current = first_crossing_by_robot.get(robot_id)
        if current is None or anchor_key < current[0]:
            first_crossing_by_robot[robot_id] = (anchor_key, timed_detail)

    if malformed_detail_count:
        base_evidence["malformed_risk_detail_count"] = malformed_detail_count
    anchors = sorted(
        (item for _, item in first_crossing_by_robot.values()),
        key=lambda item: (
            _finite_sort_number(item.get("_anchor_time")),
            _finite_sort_number(item.get("sequence_index")),
            str(item.get("robot_id") or ""),
            str(item.get("task_id") or ""),
        ),
    )
    base_evidence["threshold_crossing_count"] = len(details)
    base_evidence["first_crossing_robot_count"] = len(anchors)
    if not anchors:
        base_evidence["rejection_reasons"] = [
            "no_unserved_energy_threshold_crossing"
        ]
        return EnergyActionCandidateSelection(
            candidate=None,
            status="no_eligible_energy_risk_anchor",
            evidence=base_evidence,
        )

    for detail in anchors:
        risk_level = str(detail.get("risk_level") or "")
        task_id = str(detail.get("task_id") or "")
        robot_id = str(detail.get("robot_id") or "")
        assignment = assignments.get(task_id)
        anchor_evidence: dict[str, Any] = {
            "task_id": task_id,
            "robot_id": robot_id,
            "risk_level": risk_level or "infeasible",
            "task_service_start_time": detail.get("_anchor_time"),
            "task_service_start_time_source": detail.get(
                "_anchor_time_source"
            ),
            "sequence_index": _finite_number(detail.get("sequence_index")),
            "battery_before": _finite_number(detail.get("battery_before")),
            "remaining_battery": _finite_number(
                detail.get("remaining_battery")
            ),
            "spatially_reachable": False,
            "energy_reachable": False,
            "status": "pending",
        }
        base_evidence["anchor_evaluations"].append(anchor_evidence)
        if (
            assignment is None
            or assignment.robot_id != robot_id
            or assignment.path is None
            or not assignment.path.path
        ):
            anchor_evidence["status"] = "missing_assignment_path_origin"
            continue

        battery_before = _finite_nonnegative_number(
            detail.get("battery_before")
        )
        if battery_before is None:
            anchor_evidence["status"] = (
                "invalid_or_negative_battery_before"
            )
            continue

        origin = assignment.path.path[0].position
        ranked = rank_reachable_chargers(
            origin,
            state.chargers,
            state.warehouse_map,
        )
        anchor_evidence["charge_origin"] = origin.model_dump(mode="json")
        anchor_evidence["spatial_candidate_count"] = len(ranked)
        if not ranked:
            anchor_evidence["status"] = (
                "no_registered_spatially_reachable_charger"
            )
            continue
        anchor_evidence["spatially_reachable"] = True
        charger_evaluations: list[dict[str, Any]] = []
        anchor_evidence["charger_evaluations"] = charger_evaluations
        selected = None
        selected_required_energy = None
        selected_arrival_battery = None
        for charger_candidate in ranked:
            required_energy = (
                float(charger_candidate.path_distance) * movement_rate
            )
            arrival_battery = battery_before - required_energy
            energy_reachable = arrival_battery >= -1e-9
            charger_evaluations.append(
                {
                    "charger_id": charger_candidate.charger.charger_id,
                    "static_path_distance": charger_candidate.path_distance,
                    "required_approach_energy": round(required_energy, 4),
                    "projected_arrival_battery": round(
                        max(0.0, arrival_battery)
                        if energy_reachable
                        else arrival_battery,
                        4,
                    ),
                    "spatially_reachable": True,
                    "energy_reachable": energy_reachable,
                }
            )
            if energy_reachable:
                selected = charger_candidate
                selected_required_energy = required_energy
                selected_arrival_battery = max(0.0, arrival_battery)
                break
        if selected is None:
            anchor_evidence["status"] = (
                "spatially_reachable_but_energy_unreachable"
            )
            continue

        anchor_evidence.update(
            {
                "status": "selected",
                "selected_charger_id": selected.charger.charger_id,
                "energy_reachable": True,
                "required_approach_energy": round(
                    float(selected_required_energy),
                    4,
                ),
                "projected_arrival_battery": round(
                    float(selected_arrival_battery),
                    4,
                ),
            }
        )
        base_evidence["selected_anchor_task_id"] = task_id
        base_evidence["selected_robot_id"] = robot_id
        base_evidence["selected_charger_id"] = (
            selected.charger.charger_id
        )
        return EnergyActionCandidateSelection(
            candidate={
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
                # ``reachable`` is retained for downstream compatibility.
                # The two explicit fields are the authoritative v2 evidence.
                "reachable": True,
                "spatially_reachable": True,
                "energy_reachable": True,
                "required_approach_energy": round(
                    float(selected_required_energy),
                    4,
                ),
                "projected_arrival_battery": round(
                    float(selected_arrival_battery),
                    4,
                ),
                "movement_energy_rate_per_edge": movement_rate,
                "movement_energy_rate_source": movement_rate_source,
                "target_battery": 90.0,
                "risk_level": risk_level or "infeasible",
                "remaining_battery": _finite_number(
                    detail.get("remaining_battery")
                ),
                "battery_before": battery_before,
                "sequence_index": _finite_number(
                    detail.get("sequence_index")
                ),
                "task_service_start_time": detail.get("_anchor_time"),
                "task_service_start_time_source": detail.get(
                    "_anchor_time_source"
                ),
                "evidence_source": (
                    "energy_robot_details+task_service_time+"
                    "physical_charger_registry+static_astar+"
                    "authoritative_movement_energy_rate"
                ),
            },
            status=(
                "selected_registered_spatially_and_energy_reachable_charger"
            ),
            evidence=base_evidence,
        )

    rejection_reasons = sorted(
        {
            str(item.get("status"))
            for item in base_evidence["anchor_evaluations"]
            if item.get("status") not in {None, "pending", "selected"}
        }
    )
    base_evidence["rejection_reasons"] = rejection_reasons or [
        "no_intervenable_energy_risk_anchor"
    ]
    if "spatially_reachable_but_energy_unreachable" in rejection_reasons:
        status = "no_energy_reachable_registered_charger"
    elif "invalid_or_negative_battery_before" in rejection_reasons:
        status = "no_eligible_nonnegative_battery_anchor"
    elif "no_registered_spatially_reachable_charger" in rejection_reasons:
        status = "no_registered_spatially_reachable_charger"
    else:
        status = "no_intervenable_energy_risk_anchor"
    return EnergyActionCandidateSelection(
        candidate=None,
        status=status,
        evidence=base_evidence,
    )


def _resolve_movement_energy_rate(
    plan: SchedulePlan,
) -> tuple[float | None, str, str | None]:
    """Resolve the authoritative movement rate without accepting corruption."""

    metrics = plan.metrics if isinstance(plan.metrics, dict) else {}
    if "movement_energy_rate_per_edge" not in metrics:
        return (
            DEFAULT_MOVEMENT_ENERGY_RATE_PER_EDGE,
            "path_planning_default",
            None,
        )
    raw_value = metrics.get("movement_energy_rate_per_edge")
    if (
        isinstance(raw_value, bool)
        or not isinstance(raw_value, (int, float))
        or not math.isfinite(float(raw_value))
        or float(raw_value) < 0.0
    ):
        return None, "plan.metrics", "invalid_movement_energy_rate"
    return float(raw_value), "plan.metrics", None


def _risk_anchor_time(
    detail: dict[str, Any],
    planned_start_time: int | None,
) -> tuple[tuple[Any, ...], float | None, str]:
    """Return a deterministic time key for one risk threshold crossing."""

    service_start = _finite_number(detail.get("task_service_start_time"))
    if service_start is not None:
        return (
            service_start,
            _finite_sort_number(detail.get("sequence_index")),
            str(detail.get("task_id") or ""),
        ), service_start, "task_service_start_time"
    planned_start = _finite_number(planned_start_time)
    if planned_start is not None:
        return (
            planned_start,
            _finite_sort_number(detail.get("sequence_index")),
            str(detail.get("task_id") or ""),
        ), planned_start, "assignment.planned_start_time"
    return (
        float("inf"),
        _finite_sort_number(detail.get("sequence_index")),
        str(detail.get("task_id") or ""),
    ), None, "sequence_index_fallback"


def _finite_number(value: Any) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        return None
    return float(value)


def _finite_nonnegative_number(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or number < 0.0:
        return None
    return number


def _finite_sort_number(value: Any) -> float:
    number = _finite_number(value)
    return number if number is not None else float("inf")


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
