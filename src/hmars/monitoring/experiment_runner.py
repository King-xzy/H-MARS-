"""Lightweight experiment comparison runner for H-MARS."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.utils.time_utils import utc_now_str


@dataclass
class ExperimentConfig:
    """Configuration for a lightweight H-MARS experiment."""

    experiment_name: str
    data_dir: str = "data/sample"
    strategy_names: list[str] = field(default_factory=list)
    planner_names: list[str] = field(default_factory=list)
    run_simulation: bool = True
    repeat: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


class ExperimentRunner:
    """Run repeated H-MARS workflows and collect comparable metrics."""

    def __init__(self, config: ExperimentConfig):
        """Create experiment runner."""

        self.config = config

    def run(self) -> dict[str, Any]:
        """Run a lightweight experiment and save JSON result."""

        started = time.perf_counter()
        runs = []
        repeat = max(1, self.config.repeat)
        strategies = self.config.strategy_names or ["default_langgraph"]
        for index in range(repeat):
            for strategy in strategies:
                run_started = time.perf_counter()
                limitation = "Current lightweight runner records requested strategy but uses existing LangGraph default selection."
                try:
                    state = HMARSLangGraphRunner(data_dir=self.config.data_dir).run()
                    runs.append(self._summarize_state(state, strategy, time.perf_counter() - run_started, limitation))
                except Exception as exc:
                    runs.append(
                        {
                            "strategy_name": strategy,
                            "success": False,
                            "error": str(exc),
                            "runtime_seconds": round(time.perf_counter() - run_started, 4),
                            "limitation": limitation,
                        }
                    )
        result = {
            "experiment_name": self.config.experiment_name,
            "data_dir": self.config.data_dir,
            "config": asdict(self.config),
            "run_count": len(runs),
            "runs": runs,
            "runtime_seconds": round(time.perf_counter() - started, 4),
            "saved_path": None,
            "generated_at": utc_now_str(),
        }
        result["saved_path"] = self._save_result(result)
        return result

    def _summarize_state(self, state: dict[str, Any], strategy: str, runtime_seconds: float, limitation: str) -> dict[str, Any]:
        best_plan = state.get("best_plan", {}) if isinstance(state, dict) else {}
        metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
        simulation = state.get("simulation_result", {}) if isinstance(state, dict) else {}
        sim_metrics = simulation.get("metrics", {}) if isinstance(simulation, dict) else {}
        return {
            "strategy_name": strategy,
            "success": True,
            "best_plan_id": best_plan.get("plan_id"),
            "best_score": metrics.get("game_total_score") or best_plan.get("total_score"),
            "completion_rate": sim_metrics.get("completion_rate"),
            "total_replan_count": sim_metrics.get("total_replan_count"),
            "rule_violation_count": metrics.get("rule_violation_count"),
            "traffic_conflict_count": metrics.get("traffic_conflict_count"),
            "energy_risk_score": metrics.get("energy_risk_score"),
            "runtime_seconds": round(runtime_seconds, 4),
            "limitation": limitation,
        }

    def _save_result(self, result: dict[str, Any]) -> str:
        output_dir = resolve_output_path("outputs/metrics")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        path = output_dir / f"experiment_{self.config.experiment_name}_{timestamp}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)
