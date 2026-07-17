"""Tests for ExperimentRunner."""

from hmars.monitoring.experiment_runner import ExperimentConfig, ExperimentRunner


class FakeRunner:
    """Fake LangGraph runner for experiments."""

    def __init__(self, data_dir="data/sample"):
        self.data_dir = data_dir

    def run(self):
        return {
            "best_plan": {
                "plan_id": "p1",
                "total_score": 0.8,
                "metrics": {
                    "game_total_score": 0.8,
                    "rule_violation_count": 1,
                    "traffic_conflict_count": 0,
                    "energy_risk_score": 0.1,
                },
            },
            "simulation_result": {"metrics": {"completion_rate": 1.0, "total_replan_count": 0}},
        }


def test_experiment_config_and_runner(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("hmars.monitoring.experiment_runner.HMARSLangGraphRunner", FakeRunner)
    config = ExperimentConfig(experiment_name="unit", strategy_names=["s1"], repeat=1)
    result = ExperimentRunner(config).run()
    assert result["run_count"] == 1
    assert result["runs"][0]["best_score"] == 0.8
    assert result["saved_path"]
