"""Post-simulation quality evidence and optimization feedback gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from hmars.core.enums import RobotStatus, TaskStatus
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


class SimulationQualityGate:
    """Decide whether observed execution must return to OptimizationLoop."""

    def evaluate(self, report: SimulationQualityReport) -> dict:
        reasons = []
        if report.actual_completion < 0.90:
            reasons.append("actual_completion_below_0.90")
        if report.collision_count > 0:
            reasons.append("runtime_collision_detected")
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
) -> SimulationQualityReport:
    """Aggregate frame-level observations into a stable feedback contract."""

    last = frames[-1] if frames else None
    tasks = last.task_states if last else []
    robots = last.robot_states if last else []
    completed = sum(task.status == TaskStatus.COMPLETED for task in tasks)
    return SimulationQualityReport(
        actual_completion=round(completed / max(len(tasks), 1), 4),
        deadline_delay=round(sum(max(0, task.delay) for task in tasks), 4),
        collision_count=sum(len(frame.conflicts) for frame in frames),
        waiting_time=sum(
            sum(robot.status == RobotStatus.IDLE for robot in frame.robot_states)
            for frame in frames
        ),
        energy_failure=sum(robot.fault_reason == "battery_depleted" for robot in robots),
        replan_success=(
            round(successful_replans / total_replans, 4)
            if total_replans
            else 1.0
        ),
    )
