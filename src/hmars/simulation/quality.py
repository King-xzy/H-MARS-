"""Post-simulation quality evidence and optimization feedback gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hmars.core.enums import TaskStatus
from hmars.simulation.runtime_conflicts import RuntimeConflictReport
from hmars.simulation.schemas import SimulationFrame


@dataclass(frozen=True)
class SimulationQualityReport:
    """Observed execution quality fed back into schedule optimization."""

    actual_completion: float
    deadline_delay: float
    collision_count: int
    waiting_time: int
    energy_failure: int
    replan_success: float
    runtime_collision_events: int = 0
    edge_swap_events: int = 0
    runtime_narrow_aisle_capacity_events: int = 0
    shared_resource_waits: int = 0
    congestion_exposure_samples: int = 0
    proximity_warnings: int = 0
    duplicate_frame_samples_removed: int = 0
    legacy_collision_sample_count: int = 0
    collision_count_deprecated: bool = True


class SimulationQualityGate:
    """Decide whether observed execution must return to OptimizationLoop."""

    def evaluate(self, report: SimulationQualityReport) -> dict:
        reasons = []
        if report.actual_completion < 0.90:
            reasons.append("actual_completion_below_0.90")
        if report.runtime_collision_events > 0:
            reasons.append("runtime_collision_detected")
        if report.edge_swap_events > 0:
            reasons.append("runtime_edge_swap_detected")
        if report.runtime_narrow_aisle_capacity_events > 0:
            reasons.append("runtime_narrow_aisle_capacity_detected")
        if report.energy_failure > 0:
            reasons.append("runtime_energy_failure")
        if report.replan_success < 0.50:
            reasons.append("replan_success_below_0.50")
        return {
            "accepted": not reasons,
            "should_optimize": bool(reasons),
            "return_to_optimization": bool(reasons),
            "reasons": reasons,
            "report": asdict(report),
        }


def build_simulation_quality_report(
    frames: list[SimulationFrame],
    successful_replans: int,
    total_replans: int,
    runtime_conflict_report: RuntimeConflictReport | dict[str, Any] | None = None,
    execution_metrics: dict[str, Any] | None = None,
) -> SimulationQualityReport:
    """Aggregate frame-level observations into a stable feedback contract."""

    last = frames[-1] if frames else None
    tasks = last.task_states if last else []
    robots = last.robot_states if last else []
    completed = sum(task.status == TaskStatus.COMPLETED for task in tasks)
    conflicts = (
        runtime_conflict_report.to_dict()
        if isinstance(runtime_conflict_report, RuntimeConflictReport)
        else dict(runtime_conflict_report or {})
    )
    metrics = dict(execution_metrics or {})
    task_metrics = metrics.get("task_metrics", {}) if isinstance(metrics.get("task_metrics"), dict) else {}
    deadline_metrics = (
        metrics.get("deadline_metrics", {})
        if isinstance(metrics.get("deadline_metrics"), dict)
        else {}
    )
    energy_metrics = metrics.get("energy_metrics", {}) if isinstance(metrics.get("energy_metrics"), dict) else {}
    runtime_collisions = int(conflicts.get("runtime_collision_events", 0) or 0)
    edge_swaps = int(conflicts.get("edge_swap_events", 0) or 0)
    narrow_aisle_events = int(
        conflicts.get("runtime_narrow_aisle_capacity_events", 0) or 0
    )
    compatibility_collision_count = runtime_collisions + edge_swaps
    actual_completion = float(
        task_metrics.get(
            "completion_rate",
            round(completed / max(len(tasks), 1), 4),
        )
    )
    deadline_delay = float(
        deadline_metrics.get(
            "total_lateness",
            sum(max(0, task.delay) for task in tasks),
        )
    )
    energy_failure = int(
        energy_metrics.get(
            "energy_failure_count",
            sum(robot.fault_reason == "battery_depleted" for robot in robots),
        )
    )
    return SimulationQualityReport(
        actual_completion=round(actual_completion, 4),
        deadline_delay=round(deadline_delay, 4),
        # Compatibility alias: this is no longer a frame-sample count.
        collision_count=compatibility_collision_count,
        waiting_time=int(conflicts.get("shared_resource_wait_samples", 0) or 0),
        energy_failure=energy_failure,
        replan_success=(
            round(successful_replans / total_replans, 4)
            if total_replans
            else 1.0
        ),
        runtime_collision_events=runtime_collisions,
        edge_swap_events=edge_swaps,
        runtime_narrow_aisle_capacity_events=narrow_aisle_events,
        shared_resource_waits=int(conflicts.get("shared_resource_waits", 0) or 0),
        congestion_exposure_samples=int(conflicts.get("congestion_exposure_samples", 0) or 0),
        proximity_warnings=int(conflicts.get("proximity_warnings", 0) or 0),
        duplicate_frame_samples_removed=int(conflicts.get("duplicate_frame_samples_removed", 0) or 0),
        legacy_collision_sample_count=int(conflicts.get("legacy_collision_sample_count", 0) or 0),
    )
