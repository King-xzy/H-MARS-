"""Run a lightweight H-MARS experiment comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hmars.monitoring import ComparisonReportBuilder, ExperimentConfig, ExperimentRunner


def main() -> None:
    """Run experiment and save comparison report."""

    config = ExperimentConfig(
        experiment_name="demo_comparison",
        strategy_names=["nearest_greedy", "auction_based", "game_balanced"],
        repeat=1,
    )
    result = ExperimentRunner(config).run()
    builder = ComparisonReportBuilder()
    report = builder.build_markdown_report(result)
    report_path = builder.save_report(report)
    print(json.dumps({"experiment_path": result["saved_path"], "report_path": report_path}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
