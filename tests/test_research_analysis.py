"""Tests for research statistics and strict evidence admission."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hmars.monitoring.research_campaign import (
    CampaignIntegrityError,
    ResearchCampaign,
)
from scripts.research.analyze_campaign import (
    PHYSICAL_ENERGY_EVIDENCE_FIELDS,
    REQUIRED_ANALYSIS_EVIDENCE_FIELDS,
    _schema_version_at_least,
    _completed_result_summary,
    aggregate_scenario_clusters,
    analyze_campaign,
    build_llm_mode_comparisons,
    bootstrap_mean_difference_ci,
    complete_blocks,
    friedman_test,
    holm_adjust,
    load_valid_completed_cases,
    mcnemar_exact,
    paired_binary_values,
    paired_cohen_dz,
    paired_permutation_test,
    paired_values,
    wilcoxon_signed_rank,
)


def test_physical_energy_evidence_contract_is_version_gated() -> None:
    assert _schema_version_at_least("2.3", (2, 3)) is True
    assert _schema_version_at_least("2.2", (2, 3)) is False
    assert _schema_version_at_least(None, (2, 3)) is False
    assert {
        "planning_energy_model_hash",
        "execution_energy_model_hash",
        "execution_charging_request_conservation_ok",
        "execution_duplicate_charging_action_declaration_count",
    }.issubset(PHYSICAL_ENERGY_EVIDENCE_FIELDS)


def _schema_bound_completed_campaign(
    tmp_path: Path,
    *,
    campaign_schema: str,
    record_schema: str,
) -> ResearchCampaign:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "input.json").write_text("{}", encoding="utf-8")
    campaign = ResearchCampaign.create(
        tmp_path / "campaign",
        campaign_id="schema-bound-analysis",
        cases=[
            {
                "case_id": "case-1",
                "parameters": {
                    "dataset_hash": "dataset-1",
                    "treatment_id": "M0",
                },
            }
        ],
        config={
            "phase": "development",
            "campaign_schema_version": campaign_schema,
        },
        data_paths=[data_dir],
        git_commit="a" * 40,
    )
    claim = campaign.claim_case("case-1", resume=True)
    artifact = campaign.attempt_output_dir(
        "case-1",
        claim.attempt_id or "",
    ) / "raw.json"
    artifact.write_text("{}", encoding="utf-8")
    result = {
        "schema_version": record_schema,
        "valid_completed_case": True,
        "treatment_integrity_valid": True,
        "integrity_failures": [],
        "case_id": "case-1",
        "dataset_hash": "dataset-1",
        "treatment_id": "M0",
        "treatment_family": "collaboration",
        "run_mode": "mock",
        "repeat": 1,
        "canonical_score": 0.8,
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
            "planning_plan_id": "plan-1",
            "planning_plan_fingerprint": "plan-fingerprint",
            "simulation_initial_plan_id": "plan-1",
            "simulation_final_plan_id": "plan-1",
            "simulation_final_plan_fingerprint": "plan-fingerprint",
            "replan_chain_continuous": True,
            "observed_evaluation_weight_hash": "weights",
            "hard_constraint_feasible": True,
            "execution_replan_policy": "adaptive_safe",
        }
    )
    campaign.complete_attempt(
        "case-1",
        claim.attempt_id or "",
        result_summary=result,
        output_paths=[artifact],
    )
    return campaign


def test_campaign_schema_23_rejects_record_schema_downgrade(
    tmp_path: Path,
) -> None:
    campaign = _schema_bound_completed_campaign(
        tmp_path,
        campaign_schema="2.3",
        record_schema="2.2",
    )

    valid, excluded = load_valid_completed_cases(campaign.root)

    assert valid == []
    assert len(excluded) == 1
    assert "campaign_record_schema_mismatch:2.3->2.2" in excluded[0][
        "reason"
    ]
    assert "missing_required_evidence:" in excluded[0]["reason"]


def test_legacy_campaign_schema_22_record_remains_readable(
    tmp_path: Path,
) -> None:
    campaign = _schema_bound_completed_campaign(
        tmp_path,
        campaign_schema="2.2",
        record_schema="2.2",
    )

    valid, excluded = load_valid_completed_cases(campaign.root)

    assert len(valid) == 1
    assert excluded == []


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


def _repeat_record(
    scenario: int,
    treatment: str,
    mode: str,
    repeat: int,
    score: float,
    *,
    safe: bool = True,
    independently_executed: bool = True,
) -> tuple[dict, dict]:
    cluster_id = f"cluster-{scenario:02d}"
    run_id = f"run-{scenario:02d}-{treatment}-{mode}-{repeat}"
    record = {
        "case_id": run_id,
        "run_record_id": run_id,
        "scenario_cluster_id": cluster_id,
        "mode_repeat_pair_id": f"pair-{scenario:02d}-{treatment}-{repeat}",
        "dataset_hash": f"dataset-{scenario:02d}",
        "run_mode": mode,
        "repeat": repeat,
        "analysis_family": "collaboration",
        "analysis_treatment_id": treatment,
        "canonical_score": score,
        "completion_rate": 1.0 if safe else 0.9,
        "runtime_collision_events": 0 if safe else 1,
        "edge_swap_events": 0,
        "energy_failure_count": 0,
        "failed_tasks": 0 if safe else 1,
        "hard_constraint_feasible": safe,
        "perfect_completion": safe,
        "zero_execution_failure": safe,
        "planning_plan_fingerprint": f"plan-{scenario:02d}-{treatment}",
        "simulation_final_plan_fingerprint": (
            f"final-{scenario:02d}-{treatment}"
        ),
        "executed_independently": independently_executed,
    }
    flow = {
        key: record[key]
        for key in (
            "case_id",
            "run_record_id",
            "scenario_cluster_id",
            "mode_repeat_pair_id",
            "run_mode",
            "repeat",
            "analysis_family",
            "analysis_treatment_id",
            "executed_independently",
        )
    }
    flow.update(
        {
            "outcome_status": "completed_valid",
            "valid_completed": True,
            "llm_fallback_or_failed": False,
        }
    )
    return record, flow


def test_llm_repeats_are_aggregated_to_25_scenario_inferential_units() -> None:
    cases: list[dict] = []
    flow: list[dict] = []
    for scenario in range(25):
        for treatment, base in (("M0", 0.50), ("M4", 0.70)):
            for repeat in (1, 2, 3):
                record, run_flow = _repeat_record(
                    scenario,
                    treatment,
                    "fast_real",
                    repeat,
                    base + repeat * 0.01,
                    safe=not (scenario == 0 and treatment == "M4" and repeat == 2),
                )
                cases.append(record)
                flow.append(run_flow)

    units, cluster_flow, exclusions, diagnostics = aggregate_scenario_clusters(
        cases,
        flow,
        metrics=("canonical_score", "completion_rate"),
    )

    assert exclusions == []
    assert len(units) == 50
    assert len(cluster_flow) == 50
    pairs = paired_values(units, "M0", "M4", "canonical_score")
    assert len(pairs) == 25
    assert pairs[0] == pytest.approx((0.52, 0.72))
    first_m4 = next(
        item
        for item in units
        if item["scenario_cluster_id"] == "cluster-00"
        and item["analysis_treatment_id"] == "M4"
    )
    assert first_m4["zero_execution_failure"] is False
    assert first_m4["any_runtime_collision_event"] is True
    summary = first_m4["repeat_metric_summaries"]["canonical_score"]
    assert summary["count"] == 3
    assert summary["mean"] == pytest.approx(0.72)
    assert summary["standard_deviation"] == pytest.approx(0.01)
    assert summary["minimum"] == pytest.approx(0.71)
    assert summary["maximum"] == pytest.approx(0.73)
    assert summary["range"] == pytest.approx(0.02)
    assert len(diagnostics) == 50


def test_failed_real_llm_repeat_cannot_be_masked_by_two_successes() -> None:
    cases: list[dict] = []
    flow: list[dict] = []
    for repeat in (1, 2, 3):
        record, run_flow = _repeat_record(
            0,
            "M4",
            "fast_real",
            repeat,
            0.8 + repeat * 0.01,
        )
        if repeat == 2:
            run_flow.update(
                {
                    "outcome_status": "completed_invalid",
                    "valid_completed": False,
                    "llm_fallback_or_failed": True,
                }
            )
        else:
            cases.append(record)
        flow.append(run_flow)

    units, cluster_flow, exclusions, diagnostics = aggregate_scenario_clusters(
        cases,
        flow,
        metrics=("canonical_score",),
    )

    assert units == []
    assert len(exclusions) == 1
    assert exclusions[0]["failed_or_fallback_repeat_count"] == 1
    assert cluster_flow[0]["valid_completed"] is False
    assert cluster_flow[0]["repeat_failure_rate"] == pytest.approx(1 / 3)
    assert cluster_flow[0]["llm_fallback_or_failed_repeat_count"] == 1
    assert diagnostics[0]["outcome_status"] == "cluster_incomplete"


def test_deterministic_repeats_require_identical_plan_fingerprints() -> None:
    cases: list[dict] = []
    flow: list[dict] = []
    for repeat in (1, 2, 3):
        record, run_flow = _repeat_record(
            0,
            "A3",
            "deterministic",
            repeat,
            0.8,
        )
        cases.append(record)
        flow.append(run_flow)
    units, _, _, _ = aggregate_scenario_clusters(
        cases,
        flow,
        metrics=("canonical_score",),
    )
    assert len(units) == 1

    cases[-1]["simulation_final_plan_fingerprint"] = "divergent-final-plan"
    with pytest.raises(CampaignIntegrityError, match="fingerprints diverged"):
        aggregate_scenario_clusters(
            cases,
            flow,
            metrics=("canonical_score",),
        )


def test_llm_mode_comparisons_pair_scenario_clusters_and_ignore_g5_alias() -> None:
    cases: list[dict] = []
    flow: list[dict] = []
    for scenario in range(25):
        for mode, base in (
            ("mock", 0.70),
            ("fast_real", 0.75),
            ("full_real", 0.80),
        ):
            for repeat in (1, 2, 3):
                record, run_flow = _repeat_record(
                    scenario,
                    "M4",
                    mode,
                    repeat,
                    base + repeat * 0.001,
                )
                cases.append(record)
                flow.append(run_flow)
                alias = dict(record)
                alias.update(
                    {
                        "analysis_family": "debate",
                        "analysis_treatment_id": "G5",
                        "executed_independently": False,
                    }
                )
                alias_flow = dict(run_flow)
                alias_flow.update(
                    {
                        "analysis_family": "debate",
                        "analysis_treatment_id": "G5",
                        "executed_independently": False,
                    }
                )
                cases.append(alias)
                flow.append(alias_flow)

    units, cluster_flow, exclusions, _ = aggregate_scenario_clusters(
        cases,
        flow,
        metrics=("canonical_score",),
    )
    assert exclusions == []
    comparisons = build_llm_mode_comparisons(
        units,
        cluster_flow,
        metrics=("canonical_score",),
        bootstrap_samples=1000,
        permutation_samples=1000,
        random_seed=7,
    )
    continuous = [
        item
        for item in comparisons
        if item["metric"] == "canonical_score"
    ]
    assert len(continuous) == 3
    assert {item["analysis_treatment_id"] for item in continuous} == {"M4"}
    assert {item["pair_count"] for item in continuous} == {25}
    assert all(
        item["permutation"]["resampling_unit"] == "scenario_cluster"
        for item in continuous
    )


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
