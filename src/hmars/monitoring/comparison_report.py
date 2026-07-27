"""Markdown comparison report builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.utils.time_utils import utc_now_str


class ComparisonReportBuilder:
    """Build and save experiment comparison reports."""

    def build_markdown_report(self, experiment_result: dict[str, Any]) -> str:
        """Build a markdown comparison report."""

        runs = experiment_result.get("runs", [])
        best = self._best_run(runs)
        lines = [
            f"# Experiment Comparison: {experiment_result.get('experiment_name', 'unknown')}",
            "",
            f"- Dataset: `{experiment_result.get('data_dir', 'data/sample')}`",
            f"- Run count: {experiment_result.get('run_count', len(runs))}",
            f"- Generated at: {experiment_result.get('generated_at', '')}",
            "",
            "## Metrics",
            "",
            "| Strategy | Success | Best Score | Completion Rate | Replans | Rule Violations | Traffic Conflicts | Energy Risk | Runtime(s) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for run in runs:
            lines.append(
                "| {strategy} | {success} | {score} | {completion} | {replans} | {rules} | {traffic} | {energy} | {runtime} |".format(
                    strategy=run.get("strategy_name", "-"),
                    success=run.get("success", False),
                    score=run.get("best_score", "-"),
                    completion=run.get("completion_rate", "-"),
                    replans=run.get("total_replan_count", "-"),
                    rules=run.get("rule_violation_count", "-"),
                    traffic=run.get("traffic_conflict_count", "-"),
                    energy=run.get("energy_risk_score", "-"),
                    runtime=run.get("runtime_seconds", "-"),
                )
            )
        lines.extend(
            [
                "",
                "## Best Result",
                "",
                f"- Strategy: {best.get('strategy_name', '-') if best else '-'}",
                f"- Best score: {best.get('best_score', '-') if best else '-'}",
                "",
                "## Risk Notes",
                "",
                "Current lightweight comparison records requested strategies while reusing the existing H-MARS workflow. Strategy-specific switches can be deepened in later experimental modules.",
                "",
                "## Conclusion",
                "",
                "Use this report as a reproducible baseline for comparing scheduling quality, rule compliance, safety, energy, and replanning behavior.",
                "",
                "## Next Improvements",
                "",
                "- Add explicit strategy injection for allocator and planner tools.",
                "- Run larger scenario batches.",
                "- Export figures for thesis experiments.",
            ]
        )
        return "\n".join(lines)

    def save_report(self, report: str, output_dir: str = "outputs/reports") -> str:
        """Save markdown report."""

        target = resolve_output_path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
        path = target / f"experiment_comparison_{timestamp}.md"
        path.write_text(report, encoding="utf-8")
        return str(path)

    @staticmethod
    def _best_run(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
        successful = [run for run in runs if run.get("success")]
        if not successful:
            return None
        return max(successful, key=lambda run: float(run.get("best_score") or 0))
