"""Aggregate H-MARS metrics from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path


class MetricsCollector:
    """Collect latest scheduling, simulation, agent, and system metrics."""

    def __init__(
        self,
        schedules_dir: str = "outputs/schedules",
        reports_dir: str = "outputs/reports",
        traces_dir: str = "outputs/agent_traces",
    ):
        """Create metrics collector."""

        self.schedules_dir = resolve_output_path(schedules_dir)
        self.reports_dir = resolve_output_path(reports_dir)
        self.traces_dir = resolve_output_path(traces_dir)

    def collect_latest_metrics(self) -> dict[str, Any]:
        """Collect a compact cross-system metrics snapshot."""

        simulation = self.collect_simulation_metrics()
        game = self.collect_game_scoring_metrics()
        agent = self.collect_agent_metrics()
        system = self.collect_system_metrics()
        return {
            "best_score": game.get("best_score"),
            "best_plan_id": game.get("best_plan_id"),
            "rule_compliance_score": game.get("rule_compliance_score"),
            "traffic_safety_score": game.get("traffic_safety_score"),
            "energy_safety_score": game.get("energy_safety_score"),
            "completion_rate": simulation.get("completion_rate"),
            "total_replan_count": simulation.get("total_replan_count"),
            "a2a_message_count": agent.get("a2a_message_count", 0),
            "a2a_opinion_count": agent.get("a2a_opinion_count", 0),
            "llm_provider_actual": agent.get("llm_provider_actual"),
            "mock_fallback": agent.get("mock_fallback"),
            "report_count": system.get("report_count", 0),
            "artifact_count": system.get("artifact_count", 0),
        }

    def collect_simulation_metrics(self) -> dict[str, Any]:
        """Collect metrics from the latest simulation result."""

        data = self._read_latest_json(self.schedules_dir, "simulation_result")
        metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
        return {
            "completion_rate": metrics.get("completion_rate", 0.0),
            "total_replan_count": metrics.get("total_replan_count", 0),
            "completed_task_count": metrics.get("completed_task_count", 0),
            "failed_task_count": metrics.get("failed_task_count", 0),
            "event_count": metrics.get("event_count", len(data.get("injected_events", [])) if isinstance(data, dict) else 0),
        }

    def collect_game_scoring_metrics(self) -> dict[str, Any]:
        """Collect best plan and game metrics from latest schedule-like artifacts."""

        data = self._read_latest_json(self.schedules_dir, "schedule") or self._read_latest_json(self.traces_dir, "langgraph_trace")
        best_plan = data.get("best_plan", {}) if isinstance(data, dict) else {}
        metrics = best_plan.get("metrics", {}) if isinstance(best_plan, dict) else {}
        return {
            "best_plan_id": best_plan.get("plan_id") or data.get("best_plan_id") if isinstance(data, dict) else None,
            "best_score": metrics.get("game_total_score") or best_plan.get("total_score") if isinstance(best_plan, dict) else None,
            "rule_compliance_score": metrics.get("rule_compliance_score"),
            "traffic_safety_score": metrics.get("game_traffic_safety_score"),
            "energy_safety_score": metrics.get("game_energy_safety_score"),
            "rule_violation_count": metrics.get("rule_violation_count"),
            "traffic_conflict_count": metrics.get("traffic_conflict_count"),
            "energy_risk_score": metrics.get("energy_risk_score"),
        }

    def collect_agent_metrics(self) -> dict[str, Any]:
        """Collect A2A and LLM trace metrics."""

        messages = self._read_latest_json(self.traces_dir, "a2a_messages")
        opinions = self._read_latest_json(self.traces_dir, "a2a_opinions")
        llm = self._read_latest_json(self.traces_dir, "llm_traces")
        message_count = len(messages.get("messages", messages if isinstance(messages, list) else [])) if messages else 0
        opinion_count = len(opinions.get("opinions", opinions if isinstance(opinions, list) else [])) if opinions else 0
        records = llm.get("records", llm if isinstance(llm, list) else []) if llm else []
        provider = records[0].get("provider") if records and isinstance(records[0], dict) else None
        return {
            "a2a_message_count": message_count,
            "a2a_opinion_count": opinion_count,
            "llm_provider_actual": provider,
            "mock_fallback": provider == "mock",
            "llm_trace_count": len(records) if isinstance(records, list) else 0,
        }

    def collect_system_metrics(self) -> dict[str, Any]:
        """Collect basic artifact counts."""

        dirs = [self.schedules_dir, self.reports_dir, self.traces_dir]
        report_count = len([path for path in self.reports_dir.glob("*") if path.is_file()]) if self.reports_dir.exists() else 0
        artifact_count = sum(len([path for path in directory.glob("*") if path.is_file()]) for directory in dirs if directory.exists())
        return {"report_count": report_count, "artifact_count": artifact_count}

    def _read_latest_json(self, directory: Path, pattern: str) -> dict[str, Any] | list[Any] | None:
        if not directory.exists():
            return None
        files = [path for path in directory.glob("*.json") if pattern in path.name]
        if not files:
            return None
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        try:
            return json.loads(files[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
