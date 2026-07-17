"""Tests for comparison report builder."""

from pathlib import Path

from hmars.monitoring.comparison_report import ComparisonReportBuilder


def test_comparison_report_build_and_save(tmp_path):
    builder = ComparisonReportBuilder()
    report = builder.build_markdown_report(
        {
            "experiment_name": "unit",
            "data_dir": "data/sample",
            "run_count": 1,
            "runs": [{"strategy_name": "s1", "success": True, "best_score": 0.9}],
        }
    )
    assert "# Experiment Comparison" in report
    path = builder.save_report(report, str(tmp_path))
    assert Path(path).exists()
