"""Traffic management analysis for H-MARS planned schedules."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from hmars.algorithms.conflict_detector import ConflictDetector
from hmars.algorithms.congestion_pricing import CongestionPricing
from hmars.algorithms.deadlock_detector import DeadlockDetector
from hmars.algorithms.right_of_way import RightOfWayDecision, RightOfWayManager
from hmars.core.models import Charger, Robot, RobotPath, SchedulePlan, Task, WarehouseMap


@dataclass(frozen=True)
class TrafficControlAction:
    """Structured traffic control recommendation."""

    action_id: str
    action_type: str
    robot_ids: list[str]
    conflict_id: str | None
    description: str
    priority: str
    metadata: dict[str, Any]


class TrafficManager:
    """Analyze path plans and recommend traffic control actions."""

    def __init__(self, warehouse_map: WarehouseMap):
        """Create a traffic manager for one warehouse map."""

        self.warehouse_map = warehouse_map
        self.conflict_detector = ConflictDetector(warehouse_map)
        self.congestion_pricing = CongestionPricing(warehouse_map)
        self.deadlock_detector = DeadlockDetector(warehouse_map)
        self.right_of_way = RightOfWayManager()

    def analyze_plan(
        self,
        plan: SchedulePlan,
        robots: list[Robot],
        tasks: list[Task],
        chargers: list[Charger] | None = None,
    ) -> dict[str, Any]:
        """Run full traffic analysis on a path-planned SchedulePlan."""

        paths = self._merge_robot_paths(plan)
        conflict_summary = self.conflict_detector.detect_all(paths, chargers)
        position_costs = self.congestion_pricing.compute_position_costs(paths)
        congestion_summary = self.congestion_pricing.summarize_congestion(position_costs)
        deadlock_summary = self.deadlock_detector.detect_deadlock_risks(paths)
        robot_time_samples = max(
            1,
            sum(len(path.path) for path in paths),
        )
        evaluated_position_count = max(1, len(position_costs))
        soft_exposure_rate = min(
            1.0,
            float(conflict_summary["soft_risk_count"])
            / robot_time_samples,
        )
        predictive_deadlock_rate = min(
            1.0,
            float(deadlock_summary["deadlock_risk_count"])
            / robot_time_samples,
        )
        hotspot_rate = min(
            1.0,
            float(congestion_summary["hotspot_count"])
            / evaluated_position_count,
        )
        congestion_summary.update(
            {
                "evaluated_position_count": evaluated_position_count,
                "hotspot_rate": round(hotspot_rate, 6),
                "robot_time_sample_denominator": robot_time_samples,
            }
        )
        right_of_way_decisions = self.right_of_way.decide_all(
            conflict_summary["all_conflicts"],
            plan.assignments,
            tasks,
        )
        traffic_actions = self.recommend_actions(
            conflict_summary,
            right_of_way_decisions,
            deadlock_summary,
            congestion_summary,
        )
        hard_severity_score = float(
            conflict_summary["hard_severity_score"]
        )
        soft_severity_score = round(
            5.0
            * (
                0.4 * soft_exposure_rate
                + 0.3 * predictive_deadlock_rate
                + 0.3 * hotspot_rate
            ),
            4,
        )
        traffic_severity_score = round(
            hard_severity_score + soft_severity_score,
            4,
        )
        confirmed_deadlock_count = int(
            deadlock_summary.get("confirmed_deadlock_count", 0)
        )
        has_critical_conflict = (
            int(conflict_summary["hard_conflict_count"]) > 0
            or confirmed_deadlock_count > 0
        )
        return {
            "conflict_summary": conflict_summary,
            "congestion_summary": congestion_summary,
            "deadlock_summary": deadlock_summary,
            "right_of_way_decisions": right_of_way_decisions,
            "traffic_actions": traffic_actions,
            "hard_severity_score": hard_severity_score,
            "soft_severity_score": soft_severity_score,
            "soft_exposure_rate": round(soft_exposure_rate, 6),
            "predictive_deadlock_rate": round(
                predictive_deadlock_rate,
                6,
            ),
            "hotspot_rate": round(hotspot_rate, 6),
            "robot_time_sample_denominator": robot_time_samples,
            "traffic_severity_score": traffic_severity_score,
            "has_critical_conflict": has_critical_conflict,
            "recommended_next_step": self._recommended_next_step(
                has_critical_conflict,
                conflict_summary["hard_conflict_count"],
                confirmed_deadlock_count,
                conflict_summary["soft_risk_count"]
                + deadlock_summary["deadlock_risk_count"],
                congestion_summary["hotspot_count"],
            ),
        }

    def _merge_robot_paths(self, plan: SchedulePlan) -> list[RobotPath]:
        """Merge task legs so one physical robot is analyzed as one timeline."""

        merged: list[RobotPath] = []
        schedules_by_robot = {schedule.robot_id: schedule for schedule in plan.robot_schedules}
        robot_ids = {assignment.robot_id for assignment in plan.assignments if assignment.path is not None}
        for robot_id in sorted(robot_ids):
            schedule = schedules_by_robot.get(robot_id)
            if schedule is not None and schedule.route:
                steps_by_time = {step.t: step for step in schedule.route}
                steps = [steps_by_time[time_step] for time_step in sorted(steps_by_time)]
            else:
                steps_by_time = {
                    step.t: step
                    for assignment in plan.assignments
                    if assignment.robot_id == robot_id and assignment.path is not None
                    for step in assignment.path.path
                }
                steps = [steps_by_time[time_step] for time_step in sorted(steps_by_time)]
            if not steps:
                continue
            merged.append(
                RobotPath(
                    robot_id=robot_id,
                    path=steps,
                    distance=float(sum(
                        assignment.path.distance
                        for assignment in plan.assignments
                        if assignment.robot_id == robot_id and assignment.path is not None
                    )),
                    estimated_time=steps[-1].t - steps[0].t,
                    congestion_risk=max(
                        (
                            assignment.path.congestion_risk
                            for assignment in plan.assignments
                            if assignment.robot_id == robot_id and assignment.path is not None
                        ),
                        default=0.0,
                    ),
                )
            )
        return merged

    def recommend_actions(
        self,
        conflict_summary: dict[str, Any],
        right_of_way_decisions: list[RightOfWayDecision],
        deadlock_summary: dict[str, Any],
        congestion_summary: dict[str, Any],
    ) -> list[TrafficControlAction]:
        """Recommend wait, reroute, priority pass, replan, or manual review actions."""

        actions: list[TrafficControlAction] = []
        for decision in right_of_way_decisions:
            priority = "high" if decision.recommended_action in {"replan", "reroute"} else "medium"
            actions.append(
                TrafficControlAction(
                    action_id=f"action_{decision.decision_id}",
                    action_type=decision.recommended_action,
                    robot_ids=[robot_id for robot_id in [decision.granted_robot_id, *decision.waiting_robot_ids] if robot_id],
                    conflict_id=decision.conflict_id,
                    description=decision.reason,
                    priority=priority,
                    metadata={"priority_scores": decision.priority_scores},
                )
            )
        if deadlock_summary.get("confirmed_deadlock_count", 0) > 0:
            actions.append(
                TrafficControlAction(
                    action_id="action_deadlock_replan",
                    action_type="replan",
                    robot_ids=[],
                    conflict_id=None,
                    description="Deadlock risk detected; replan or insert waits before execution.",
                    priority="high",
                    metadata={
                        "confirmed_deadlock_count": deadlock_summary[
                            "confirmed_deadlock_count"
                        ]
                    },
                )
            )
        elif deadlock_summary["deadlock_risk_count"] > 0:
            actions.append(
                TrafficControlAction(
                    action_id="action_deadlock_risk_monitor",
                    action_type="wait",
                    robot_ids=[],
                    conflict_id=None,
                    description=(
                        "Wait-proximity or local-density risk detected; "
                        "monitor during execution without treating it as a "
                        "confirmed deadlock."
                    ),
                    priority="medium",
                    metadata={
                        "deadlock_risk_count": deadlock_summary[
                            "deadlock_risk_count"
                        ],
                        "classification": "soft_monitoring_risk",
                    },
                )
            )
        if congestion_summary["hotspot_count"] > 0 and conflict_summary["conflict_count"] == 0:
            actions.append(
                TrafficControlAction(
                    action_id="action_congestion_monitor",
                    action_type="wait",
                    robot_ids=[],
                    conflict_id=None,
                    description="Congestion hotspots exist; accept with monitoring or wait actions.",
                    priority="low",
                    metadata={"hotspot_count": congestion_summary["hotspot_count"]},
                )
            )
        return actions

    def apply_analysis_to_plan(self, plan: SchedulePlan, analysis: dict[str, Any]) -> SchedulePlan:
        """Write traffic analysis metrics, violations, and explanation into a plan."""

        updated = deepcopy(plan)
        conflict_summary = analysis["conflict_summary"]
        deadlock_summary = analysis["deadlock_summary"]
        congestion_summary = analysis["congestion_summary"]
        updated.metrics.update(
            {
                "traffic_conflict_count": conflict_summary["conflict_count"],
                "traffic_hard_conflict_count": conflict_summary[
                    "hard_conflict_count"
                ],
                "traffic_soft_risk_count": conflict_summary["soft_risk_count"],
                "traffic_soft_exposure_sample_count": conflict_summary[
                    "soft_risk_count"
                ],
                "traffic_soft_exposure_rate": analysis[
                    "soft_exposure_rate"
                ],
                "traffic_vertex_conflict_count": len(conflict_summary["vertex_conflicts"]),
                "traffic_edge_conflict_count": len(conflict_summary["edge_conflicts"]),
                "traffic_resource_capacity_conflict_count": len(
                    conflict_summary["resource_capacity_conflicts"]
                ),
                "traffic_narrow_aisle_conflict_count": len(conflict_summary["narrow_aisle_conflicts"]),
                "traffic_charger_zone_conflict_count": len(
                    conflict_summary["charger_capacity_conflicts"]
                ),
                "traffic_charger_zone_congestion_count": len(
                    conflict_summary["charger_zone_conflicts"]
                ),
                "traffic_workstation_congestion_count": len(conflict_summary["workstation_congestion"]),
                # Compatibility field consumed by safety scoring now carries
                # confirmed events only.  Predictive heuristics are exposed
                # separately and remain soft monitoring evidence.
                "deadlock_risk_count": deadlock_summary.get(
                    "confirmed_deadlock_count",
                    0,
                ),
                "predictive_deadlock_risk_count": deadlock_summary[
                    "deadlock_risk_count"
                ],
                "predictive_deadlock_risk_rate": analysis[
                    "predictive_deadlock_rate"
                ],
                "confirmed_deadlock_count": deadlock_summary.get(
                    "confirmed_deadlock_count",
                    0,
                ),
                "congestion_hotspot_count": congestion_summary["hotspot_count"],
                "congestion_summary": congestion_summary,
                "rule_congestion_checked": True,
                "traffic_severity_score": analysis["traffic_severity_score"],
                "traffic_hard_severity_score": analysis[
                    "hard_severity_score"
                ],
                "traffic_soft_severity_score": analysis[
                    "soft_severity_score"
                ],
                "has_critical_conflict": analysis["has_critical_conflict"],
                "recommended_next_step": analysis["recommended_next_step"],
                "traffic_action_count": len(analysis["traffic_actions"]),
                "traffic_conflict_details": [
                    {
                        "conflict_id": conflict.conflict_id,
                        "conflict_type": conflict.conflict_type,
                        "time_step": conflict.time_step,
                        "position": conflict.position.model_dump(mode="json") if conflict.position else None,
                        "robot_ids": conflict.robot_ids,
                        "description": conflict.description,
                    }
                    for conflict in conflict_summary["all_observations"][:30]
                ],
                "traffic_soft_risk_details": [
                    {
                        "risk_id": risk.conflict_id,
                        "risk_type": risk.conflict_type,
                        "time_step": risk.time_step,
                        "position": (
                            risk.position.model_dump(mode="json")
                            if risk.position
                            else None
                        ),
                        "robot_ids": risk.robot_ids,
                        "description": risk.description,
                    }
                    for risk in conflict_summary["soft_risks"][:30]
                ],
                "deadlock_risk_details": [
                    *deadlock_summary.get("wait_proximity_exposures", [])[:10],
                    *deadlock_summary.get("local_blocking_clusters", [])[:10],
                ],
            }
        )
        for conflict in conflict_summary["all_conflicts"][:10]:
            updated.violations.append(f"traffic_conflict:{conflict.conflict_type}:{conflict.conflict_id}")
        updated.explanation = (
            f"{updated.explanation} Traffic analysis found "
            f"{conflict_summary['hard_conflict_count']} hard conflicts, "
            f"{conflict_summary['soft_risk_count']} soft traffic observations, "
            f"{deadlock_summary['deadlock_risk_count']} predictive deadlock risks, "
            f"{deadlock_summary.get('confirmed_deadlock_count', 0)} confirmed "
            f"deadlocks, "
            f"{congestion_summary['hotspot_count']} congestion hotspots; "
            f"recommended_next_step={analysis['recommended_next_step']}."
        ).strip()
        return updated

    def _recommended_next_step(
        self,
        has_critical_conflict: bool,
        hard_conflict_count: int,
        confirmed_deadlock_count: int,
        soft_risk_count: int,
        hotspot_count: int,
    ) -> str:
        if (
            has_critical_conflict
            or hard_conflict_count > 0
            or confirmed_deadlock_count > 0
        ):
            return "replan_required"
        if soft_risk_count > 0 or hotspot_count > 0:
            return "accept_with_wait_actions"
        return "accept_plan"


def traffic_action_to_dict(action: TrafficControlAction) -> dict[str, Any]:
    """Serialize a traffic action dataclass."""

    return asdict(action)
