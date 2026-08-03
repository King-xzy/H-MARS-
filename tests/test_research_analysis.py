"""Tests for research statistics and strict evidence admission."""

from __future__ import annotations

import json
import math
from pathlib import Path

from hmars.monitoring.research_campaign import ResearchCampaign
from scripts.research.analyze_campaign import (
    REQUIRED_ANALYSIS_EVIDENCE_FIELDS,
    _completed_result_summary,
    analyze_campaign,
    bootstrap_mean_difference_ci,
    complete_blocks,
    friedman_test,
    holm_adjust,
    mcnemar_exact,
    paired_binary_values,
    paired_cohen_dz,
    paired_permutation_test,
    paired_values,
    wilcoxon_signed_rank,
)


def _case(dataset: str, treatment: str, score: float, success: bool = True):
    return {
        "dataset_hash": dataset,
        "run_mode": "mock",
        "repeat": 1,
        "treatment_family": "collaboration",
        "treatment_id": treatment,
        "canonical_score": score,
        "perfect_completion": success,
    }


def test_legacy_inline_result_summary_remains_explicitly_readable(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "input.json").write_text("{}", encoding="utf-8")
    campaign = ResearchCampaign.create(
        tmp_path / "campaign",
        campaign_id="legacy-analysis",
        cases=[{"case_id": "legacy", "parameters": {}}],
        config={"phase": "development"},
        data_paths=[data_dir],
        git_commit="a" * 40,
    )

    assert _completed_result_summary(
        campaign,
        {"result_summary": {"source": "legacy-inline"}},
    ) == {"source": "legacy-inline"}


def test_pairing_never_imputes_a_missing_treatment() -> None:
    cases = [
        _case("d1", "M0", 0.5),
        _case("d1", "M4", 0.7),
        _case("d2", "M0", 0.6),
    ]
    assert paired_values(cases, "M0", "M4", "canonical_score") == [
        (0.5, 0.7)
    ]
    assert paired_binary_values(cases, "M0", "M4", "perfect_completion") == [
        (True, True)
    ]


def test_complete_blocks_require_every_registered_group() -> None:
    cases = [
        _case("d1", "M0", 0.5),
        _case("d1", "M2", 0.6),
        _case("d1", "M4", 0.7),
        _case("d2", "M0", 0.4),
        _case("d2", "M4", 0.8),
    ]
    assert complete_blocks(cases, ["M0", "M2", "M4"], "canonical_score") == [
        [0.5, 0.6, 0.7]
    ]


def test_wilcoxon_permutation_bootstrap_and_effect_size_are_deterministic() -> None:
    differences = [0.1, 0.2, 0.3, 0.4]
    wilcoxon = wilcoxon_signed_rank(differences)
    assert wilcoxon["statistic"] == 0
    assert wilcoxon["p_value"] == 0.125
    assert wilcoxon["rank_biserial_correlation"] == 1.0

    first = paired_permutation_test(differences, iterations=2000, seed=7)
    second = paired_permutation_test(differences, iterations=2000, seed=7)
    assert first == second
    assert first["p_value"] == 0.125

    first_ci = bootstrap_mean_difference_ci(
        differences,
        iterations=1000,
        seed=7,
    )
    second_ci = bootstrap_mean_difference_ci(
        differences,
        iterations=1000,
        seed=7,
    )
    assert first_ci == second_ci
    assert first_ci["lower"] <= 0.25 <= first_ci["upper"]
    assert paired_cohen_dz(differences) > 1


def test_friedman_detects_consistent_order_and_reports_effect() -> None:
    blocks = [
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 5.0],
        [4.0, 5.0, 6.0],
    ]
    statistic, p_value = friedman_test(blocks)
    assert statistic == 8.0
    assert 0 < p_value < 0.05
    kendalls_w = statistic / (len(blocks) * (len(blocks[0]) - 1))
    assert kendalls_w == 1.0


def test_exact_mcnemar_uses_only_discordant_pairs() -> None:
    result = mcnemar_exact(
        [(False, True)] * 6 + [(True, False)] + [(True, True)] * 3
    )
    assert result["left_failure_right_success"] == 6
    assert result["left_success_right_failure"] == 1
    assert result["discordant_pair_count"] == 7
    assert math.isclose(result["p_value"], 0.125)


def test_holm_adjustment_is_monotone_in_sorted_p_values() -> None:
    adjusted = holm_adjust([("a", 0.01), ("b", 0.04), ("c", 0.03)])
    assert adjusted["a"] == 0.03
    assert adjusted["c"] == 0.06
    assert adjusted["b"] == 0.06


def test_analysis_writes_csv_json_and_excludes_invalid_completed_contract(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "input.json").write_text("{}", encoding="utf-8")
    cases = []
    for dataset in ("d1", "d2"):
        for treatment in ("M0", "M4"):
            cases.append(
                {
                    "case_id": f"{dataset}_{treatment}",
                    "parameters": {
                        "dataset_hash": dataset,
                        "treatment_id": treatment,
                    },
                }
            )
    campaign = ResearchCampaign.create(
        tmp_path / "campaign",
        campaign_id="analysis_smoke",
        cases=cases,
        config={"phase": "development"},
        data_paths=[data_dir],
        git_commit="a" * 40,
    )
    for index, case in enumerate(cases):
        claim = campaign.claim_case(case["case_id"], resume=True)
        artifact = (
            campaign.attempt_output_dir(case["case_id"], claim.attempt_id or "")
            / "raw.json"
        )
        artifact.write_text(json.dumps({"case": case["case_id"]}), encoding="utf-8")
        treatment = case["parameters"]["treatment_id"]
        valid = case["case_id"] != "d2_M4"
        result = {
            "valid_completed_case": valid,
            "treatment_integrity_valid": valid,
            "integrity_failures": [] if valid else ["controlled_invalid_case"],
            "case_id": case["case_id"],
            "dataset_hash": case["parameters"]["dataset_hash"],
            "treatment_id": treatment,
            "treatment_family": "collaboration",
            "run_mode": "mock",
            "repeat": 1,
            "canonical_score": 0.5 + 0.1 * index,
            "completion_rate": 1.0,
            "failed_tasks": 0,
            "energy_failure_count": 0,
            "runtime_collision_events": 0,
            "edge_swap_events": 0,
            "hard_constraint_feasible": True,
            "data_origin": "controlled_synthetic_experiment_input",
        }
        for field in REQUIRED_ANALYSIS_EVIDENCE_FIELDS:
            result.setdefault(field, 0)
        result.update(
            {
                "planning_plan_id": f"plan-{case['case_id']}",
                "planning_plan_fingerprint": f"planning-fp-{case['case_id']}",
                "simulation_initial_plan_id": f"plan-{case['case_id']}",
                "simulation_final_plan_id": f"plan-{case['case_id']}",
                "simulation_final_plan_fingerprint": (
                    f"planning-fp-{case['case_id']}"
                ),
                "replan_chain_continuous": True,
                "observed_evaluation_weight_hash": "weights",
                "hard_constraint_feasible": True,
                "execution_replan_policy": "adaptive_safe",
            }
        )
        campaign.complete_attempt(
            case["case_id"],
            claim.attempt_id or "",
            result_summary=result,
            output_paths=[artifact],
        )

    report = analyze_campaign(
        campaign.root,
        bootstrap_samples=1000,
        permutation_samples=1000,
    )

    assert report["valid_case_count"] == 3
    assert report["excluded_case_count"] == 1
    assert report["registered_case_count"] == 4
    assert sum(
        row["invalid_completed_case_count"]
        for row in report["case_flow"]
    ) == 1
    assert "controlled_invalid_case" in report["exclusions"][0]["reason"]
    analysis_dir = campaign.root / "analysis"
    assert (analysis_dir / "valid_cases.csv").is_file()
    assert (analysis_dir / "excluded_cases.csv").is_file()
    assert (analysis_dir / "descriptive_statistics.csv").is_file()
    assert (analysis_dir / "paired_tests.csv").is_file()
    assert (analysis_dir / "case_flow.csv").is_file()
    assert (analysis_dir / "analysis_plan.json").is_file()
    assert (analysis_dir / "preregistered_tests.csv").is_file()
    assert (analysis_dir / "noninferiority_tests.csv").is_file()
    assert (analysis_dir / "analysis_artifact_manifest.json").is_file()
    assert (analysis_dir / "analysis_report.json").is_file()
    sidecar = json.loads(
        (analysis_dir / "analysis_report.sha256.json").read_text(encoding="utf-8")
    )
    assert len(sidecar["sha256"]) == 64
