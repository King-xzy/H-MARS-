"""Statistical analysis for hash-valid H-MARS campaign cases.

Only completed attempts that pass both campaign integrity validation and the
per-treatment execution contract are admitted.  Missing treatments remain
missing.  Real-LLM groups additionally require real API traces with zero mock
fallback; a ``mock`` run is never relabelled as real.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Keep the documented direct-script invocation self-contained.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _import_root in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from hmars.monitoring.research_campaign import (
    CampaignIntegrityError,
    ResearchCampaign,
    hash_file,
    hash_json,
)
from scripts.research.run_campaign import (
    NONINFERIORITY_RULES,
    PREREGISTERED_COMPARISONS,
)


DEFAULT_METRICS = (
    "canonical_score",
    "completion_rate",
    "minimum_battery",
    "energy_failure_count",
    "runtime_collision_events",
    "edge_swap_events",
    "shared_resource_waits",
    "execution_replan_applied_success_rate",
    "execution_replan_time_seconds",
    "execution_total_lateness",
    "execution_average_lateness_all_tasks",
    "execution_average_lateness_late_tasks",
    "execution_on_time_rate",
    "execution_deadline_utility",
    "execution_unassigned_tasks",
    "duration_seconds",
)
BINARY_METRICS = (
    "hard_constraint_feasible",
    "perfect_completion",
    "zero_execution_failure",
)
SAFETY_EVENT_METRICS = {
    "any_runtime_collision_event": "runtime_collision_events",
    "any_edge_swap_event": "edge_swap_events",
    "any_energy_failure": "energy_failure_count",
    "any_failed_task": "failed_tasks",
}
ANALYSIS_BINARY_METRICS = (*BINARY_METRICS, *SAFETY_EVENT_METRICS)
REQUIRED_ANALYSIS_EVIDENCE_FIELDS = (
    "planning_plan_id",
    "planning_plan_fingerprint",
    "simulation_initial_plan_id",
    "simulation_final_plan_id",
    "simulation_final_plan_fingerprint",
    "replan_chain_continuous",
    "observed_evaluation_weight_hash",
    "canonical_score",
    "hard_constraint_feasible",
    "planning_deadline_evaluated_task_count",
    "planning_on_time_task_count",
    "planning_average_lateness",
    "planning_average_lateness_all_tasks",
    "planning_average_lateness_late_tasks",
    "planning_on_time_rate",
    "planning_deadline_utility",
    "planning_deadline_satisfaction_normalized",
    "execution_planned_tasks",
    "execution_simulated_tasks",
    "execution_completed_tasks",
    "execution_failed_tasks",
    "execution_unassigned_tasks",
    "execution_inserted_runtime_tasks",
    "execution_completion_rate",
    "execution_total_task_count",
    "execution_completed_task_count",
    "execution_on_time_task_count",
    "execution_late_task_count",
    "execution_total_lateness",
    "execution_average_lateness",
    "execution_average_lateness_all_tasks",
    "execution_average_lateness_late_tasks",
    "execution_max_lateness",
    "execution_deadline_evaluated_task_count",
    "execution_on_time_rate",
    "execution_deadline_utility",
    "execution_deadline_satisfaction_normalized",
    "execution_minimum_battery",
    "execution_robots_below_warning_threshold",
    "execution_robots_below_critical_threshold",
    "execution_energy_failure_count",
    "execution_charging_action_count",
    "execution_unserved_charging_request_count",
    "execution_runtime_collision_events",
    "execution_edge_swap_events",
    "execution_shared_resource_waits",
    "execution_congestion_exposure_samples",
    "execution_proximity_warnings",
    "execution_duplicate_frame_samples_removed",
    "execution_quality_actual_completion",
    "execution_quality_deadline_delay",
    "execution_quality_collision_count",
    "execution_quality_waiting_time",
    "execution_quality_energy_failure",
    "execution_quality_replan_success",
    "execution_total_replan_count",
    "execution_successful_replan_count",
    "execution_failed_replan_count",
    "execution_replan_time_seconds",
    "execution_replan_policy",
)
PHYSICAL_ENERGY_EVIDENCE_FIELDS = (
    "energy_evidence_schema_version",
    "expected_energy_contract_hash",
    "planning_charging_physics_policy",
    "planning_energy_model_id",
    "planning_energy_model_scope",
    "planning_energy_model_parameters",
    "planning_energy_model_hash",
    "planning_charging_scheduler_parameters",
    "planning_charging_scheduler_parameters_hash",
    "execution_energy_model_id",
    "execution_energy_model_scope",
    "execution_energy_model_parameters",
    "execution_energy_model_hash",
    "execution_charging_request_lifecycle_version",
    "execution_initial_planned_charging_request_count",
    "execution_adopted_replan_charging_request_count",
    "execution_effective_charging_request_count",
    "execution_executed_charging_request_count",
    "execution_cancelled_charging_request_count",
    "execution_unserved_charging_request_count",
    "execution_charging_energy_shortfall_count",
    "execution_charging_energy_shortfall_total",
    "execution_orphan_charging_outcome_count",
    "execution_duplicate_charging_action_declaration_count",
    "execution_charging_request_conservation_ok",
    "execution_charging_request_conservation_delta",
    "execution_charging_request_lifecycle_record_count",
    "execution_charging_request_lifecycle_hash",
)
SOLUTION_FEASIBILITY_EVIDENCE_FIELDS = (
    "evidence_valid",
    "planning_hard_feasible",
    "execution_valid",
    "solution_feasible",
    "execution_feasibility_inputs",
    "execution_feasibility_reasons",
    "feasibility_contract",
)


def _schema_version_at_least(value: Any, minimum: tuple[int, int]) -> bool:
    """Compare the numeric major/minor prefix without breaking legacy evidence."""

    parts = str(value or "").split(".")
    try:
        observed = (int(parts[0]), int(parts[1]))
    except (IndexError, TypeError, ValueError):
        return False
    return observed >= minimum


def load_valid_completed_cases(
    campaign_root: str | Path,
    *,
    evidence_snapshot: str | Path | None = None,
    require_frozen: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load valid cases without mutating a frozen evidence source."""

    campaign = ResearchCampaign(campaign_root)
    summary, _source = _load_evidence_summary(
        campaign,
        evidence_snapshot=evidence_snapshot,
        require_frozen=require_frozen,
    )
    valid, excluded, _flow = _collect_analysis_records(campaign, summary)
    return valid, excluded


def _load_evidence_summary(
    campaign: ResearchCampaign,
    *,
    evidence_snapshot: str | Path | None,
    require_frozen: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    requested = (
        Path(evidence_snapshot).resolve()
        if evidence_snapshot is not None
        else (
            campaign.evidence_snapshot_path
            if campaign.evidence_snapshot_path.is_file()
            else None
        )
    )
    if requested is not None:
        if requested != campaign.evidence_snapshot_path.resolve():
            raise CampaignIntegrityError(
                "Analysis accepts only the campaign's canonical immutable "
                "evidence_snapshot.json."
            )
        if not campaign.verify_evidence_snapshot():
            raise CampaignIntegrityError(
                "Frozen evidence snapshot or its bound terminal artifacts failed "
                "hash validation."
            )
        snapshot = json.loads(requested.read_text(encoding="utf-8"))
        summary = snapshot.get("summary")
        if not isinstance(summary, Mapping):
            raise CampaignIntegrityError("Frozen snapshot has no valid summary.")
        return dict(summary), {
            "mode": "frozen_snapshot_read_only",
            "evidence_snapshot_path": str(requested),
            "evidence_snapshot_sha256": hash_file(requested),
            "evidence_snapshot_summary_hash": snapshot.get("summary_hash"),
        }
    if require_frozen:
        raise CampaignIntegrityError(
            "A verified evidence_snapshot.json is required for this analysis."
        )
    return campaign.rebuild_summary(), {
        "mode": "live_unfrozen_campaign",
        "evidence_snapshot_path": None,
        "evidence_snapshot_sha256": None,
        "evidence_snapshot_summary_hash": None,
    }


def _collect_analysis_records(
    campaign: ResearchCampaign,
    summary: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Return valid outcomes, exclusions, and registered-case flow records."""

    valid: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    completed_by_id = {
        str(item["case_id"]): item for item in summary.get("completed_cases", [])
    }
    failed_by_id = {
        str(item["case_id"]): item for item in summary.get("failed_cases", [])
    }
    campaign_config = campaign.manifest.get("config", {})
    campaign_config = (
        dict(campaign_config)
        if isinstance(campaign_config, Mapping)
        else {}
    )
    authoritative_schema = campaign_config.get("campaign_schema_version")
    authoritative_schema_text = (
        str(authoritative_schema) if authoritative_schema is not None else ""
    )
    campaign_requires_physical_energy = _schema_version_at_least(
        authoritative_schema,
        (2, 3),
    )
    campaign_requires_solution_feasibility = _schema_version_at_least(
        authoritative_schema,
        (2, 4),
    )
    flow: list[dict[str, Any]] = []
    for case in campaign.iter_case_specs():
        case_id = str(case["case_id"])
        parameters = (
            dict(case.get("parameters", {}))
            if isinstance(case.get("parameters"), Mapping)
            else {}
        )
        state_path = campaign.cases_dir / f"{case_id}.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        completed = completed_by_id.get(case_id)
        if completed is None:
            failed = failed_by_id.get(case_id, {})
            error = (
                failed.get("error", {})
                if isinstance(failed.get("error"), Mapping)
                else {}
            )
            state_status = str(state.get("status") or "pending")
            error_type = str(error.get("type") or "")
            outcome_status = (
                "failed_timeout"
                if state_status == "failed"
                and "timeout" in error_type.casefold()
                else state_status
            )
            flow.append(
                _flow_record(
                    case_id,
                    parameters,
                    outcome_status=outcome_status,
                    valid_completed=False,
                    error_type=error_type or None,
                    error_message=error.get("message"),
                )
            )
            excluded.append(
                {
                    "case_id": case_id,
                    "analysis_treatment_id": parameters.get(
                        "analysis_treatment_id",
                        parameters.get("treatment_id"),
                    ),
                    "reason": f"case_not_valid_completed:{state_status}",
                }
            )
            continue
        record = _completed_result_summary(campaign, completed)
        if not isinstance(record, Mapping):
            excluded.append({"case_id": case_id, "reason": "invalid_result_summary"})
            continue
        record = dict(record)
        identity = _derived_record_identity(
            {**parameters, **record},
            case_id=case_id,
        )
        for field, value in identity.items():
            record.setdefault(field, value)
        record.setdefault("case_id", case_id)
        reasons: list[str] = []
        record_schema = record.get("schema_version")
        if (
            authoritative_schema_text
            and str(record_schema or "") != authoritative_schema_text
        ):
            reasons.append(
                "campaign_record_schema_mismatch:"
                f"{authoritative_schema_text}->{record_schema or 'missing'}"
            )
        physical_energy_required = (
            campaign_requires_physical_energy
            if authoritative_schema_text
            else _schema_version_at_least(record_schema, (2, 3))
        )
        solution_feasibility_required = (
            campaign_requires_solution_feasibility
            if authoritative_schema_text
            else _schema_version_at_least(record_schema, (2, 4))
        )
        if record.get("valid_completed_case") is not True:
            reasons.append("valid_completed_case_false")
        if record.get("treatment_integrity_valid") is not True:
            reasons.extend(
                str(item) for item in record.get("integrity_failures", [])
            )
        mode = str(record.get("run_mode") or "")
        if mode in {"fast_real", "full_real"} and record.get("real_run_valid") is not True:
            reasons.append("real_llm_evidence_invalid")
        if mode == "mock" and record.get("real_run_valid") is True:
            reasons.append("mock_mislabeled_as_real")
        if record.get("data_origin") != "controlled_synthetic_experiment_input":
            reasons.append("unregistered_data_origin")
        required_evidence_fields = list(REQUIRED_ANALYSIS_EVIDENCE_FIELDS)
        if physical_energy_required:
            required_evidence_fields.extend(PHYSICAL_ENERGY_EVIDENCE_FIELDS)
        if solution_feasibility_required:
            required_evidence_fields.extend(
                SOLUTION_FEASIBILITY_EVIDENCE_FIELDS
            )
        missing_evidence = [
            field
            for field in required_evidence_fields
            if field not in record or record.get(field) is None
        ]
        if missing_evidence:
            reasons.append(
                "missing_required_evidence:" + ",".join(missing_evidence)
            )
        if physical_energy_required:
            if (
                record.get("execution_charging_request_conservation_ok")
                is not True
            ):
                reasons.append("charging_request_lifecycle_not_conserved")
            for field in (
                "execution_charging_request_conservation_delta",
                "execution_orphan_charging_outcome_count",
                "execution_duplicate_charging_action_declaration_count",
            ):
                number = _number_or_none(record.get(field))
                if number is not None and abs(number) > 1e-12:
                    reasons.append(f"invalid_physical_energy_evidence:{field}")
        if solution_feasibility_required:
            for field in (
                "evidence_valid",
                "planning_hard_feasible",
                "execution_valid",
                "solution_feasible",
            ):
                if not isinstance(record.get(field), bool):
                    reasons.append(
                        f"solution_feasibility_not_boolean:{field}"
                    )
            if record.get("evidence_valid") is not True:
                reasons.append("explicit_evidence_valid_false")
            expected_solution_feasible = bool(
                record.get("evidence_valid") is True
                and record.get("planning_hard_feasible") is True
                and record.get("execution_valid") is True
            )
            if record.get("solution_feasible") is not (
                expected_solution_feasible
            ):
                reasons.append("solution_feasibility_predicate_mismatch")
        if record.get("replan_chain_continuous") is not True:
            reasons.append("replan_chain_not_continuous")
        if not isinstance(record.get("hard_constraint_feasible"), bool):
            reasons.append("hard_constraint_feasibility_not_boolean")
        if _number_or_none(record.get("canonical_score")) is None:
            reasons.append("canonical_score_missing_or_invalid")
        if reasons:
            observed_parameters = {
                **parameters,
                **identity,
                "scenario_id": record.get(
                    "scenario_id", parameters.get("scenario_id")
                ),
                "run_mode": record.get("run_mode", parameters.get("run_mode")),
                "repeat": record.get("repeat", parameters.get("repeat")),
                "treatment_id": record.get(
                    "treatment_id", parameters.get("treatment_id")
                ),
                "analysis_treatment_id": record.get(
                    "analysis_treatment_id",
                    parameters.get("analysis_treatment_id"),
                ),
                "treatment_family": record.get(
                    "treatment_family",
                    parameters.get("treatment_family"),
                ),
                "analysis_family": record.get(
                    "analysis_family",
                    parameters.get("analysis_family"),
                ),
                "analysis_block_id": record.get(
                    "analysis_block_id",
                    parameters.get("analysis_block_id"),
                ),
            }
            flow.append(
                _flow_record(
                    case_id,
                    observed_parameters,
                    outcome_status="completed_invalid",
                    valid_completed=False,
                    error_type="TreatmentIntegrityError",
                    error_message=";".join(sorted(set(reasons))),
                )
            )
            excluded.append(
                {
                    "case_id": case_id,
                    "treatment_id": record.get("treatment_id"),
                    "analysis_treatment_id": record.get(
                        "analysis_treatment_id",
                        parameters.get("analysis_treatment_id"),
                    ),
                    "reason": ";".join(sorted(set(reasons))),
                }
            )
            continue
        record.setdefault(
            "analysis_treatment_id",
            parameters.get("analysis_treatment_id")
            or record.get("treatment_id"),
        )
        record.setdefault(
            "analysis_family",
            parameters.get("analysis_family")
            or record.get("treatment_family"),
        )
        record.setdefault(
            "analysis_block_id",
            parameters.get("analysis_block_id"),
        )
        record.setdefault("event_input_hash", parameters.get("event_input_hash"))
        record.setdefault(
            "initial_plan_block_id",
            parameters.get("initial_plan_block_id"),
        )
        record["perfect_completion"] = (
            _number(record["completion_rate"]) >= 1.0
        )
        record["zero_execution_failure"] = (
            int(_number(record.get("failed_tasks"))) == 0
            and int(_number(record.get("energy_failure_count"))) == 0
            and int(_number(record.get("runtime_collision_events"))) == 0
            and int(_number(record.get("edge_swap_events"))) == 0
        )
        attempts = _number_or_none(
            record.get("execution_replan_attempt_count")
        )
        applied = _number_or_none(
            record.get("execution_applied_replan_count")
        )
        record["execution_replan_applied_success_rate"] = (
            applied / attempts
            if attempts is not None and attempts > 0 and applied is not None
            else None
        )
        valid.append(record)
        observed_parameters = {
            **parameters,
            **identity,
            "scenario_id": record.get(
                "scenario_id", parameters.get("scenario_id")
            ),
            "run_mode": record.get("run_mode", parameters.get("run_mode")),
            "repeat": record.get("repeat", parameters.get("repeat")),
            "treatment_id": record.get("treatment_id"),
            "analysis_treatment_id": record.get("analysis_treatment_id"),
            "treatment_family": record.get("treatment_family"),
            "analysis_family": record.get("analysis_family"),
            "analysis_block_id": record.get("analysis_block_id"),
        }
        flow.append(
            _flow_record(
                case_id,
                observed_parameters,
                outcome_status="completed_valid",
                valid_completed=True,
            )
        )

    aliases = (
        campaign.manifest.get("config", {}).get("evidence_aliases", [])
        if isinstance(campaign.manifest.get("config"), Mapping)
        else []
    )
    for raw_alias in aliases:
        if not isinstance(raw_alias, Mapping):
            continue
        source = str(raw_alias.get("source_analysis_treatment_id") or "")
        target = str(raw_alias.get("analysis_treatment_id") or "")
        target_family = str(raw_alias.get("target_family") or "")
        if not source or not target or not target_family:
            continue
        source_valid = [
            item for item in valid
            if str(item.get("analysis_treatment_id")) == source
        ]
        source_flow = [
            item for item in flow
            if str(item.get("analysis_treatment_id")) == source
        ]
        for item in source_valid:
            alias = dict(item)
            alias.update(
                {
                    "treatment_id": target,
                    "analysis_treatment_id": target,
                    "treatment_family": target_family,
                    "analysis_family": target_family,
                    "evidence_alias_of_case_id": item.get("case_id"),
                    "evidence_source_run_record_id": item.get("run_record_id"),
                    "executed_independently": False,
                    "evidence_alias_reason": raw_alias.get("reason"),
                }
            )
            valid.append(alias)
        for item in source_flow:
            alias_flow = dict(item)
            alias_flow.update(
                {
                    "treatment_id": target,
                    "analysis_treatment_id": target,
                    "treatment_family": target_family,
                    "analysis_family": target_family,
                    "evidence_alias_of_case_id": item.get("case_id"),
                    "evidence_source_run_record_id": item.get("run_record_id"),
                    "executed_independently": False,
                }
            )
            flow.append(alias_flow)
    return valid, excluded, flow


def _completed_result_summary(
    campaign: ResearchCampaign,
    completed: Mapping[str, Any],
) -> Any:
    """Load a completed result through one unambiguous storage path.

    New campaign summaries carry an explicit CAS locator.  A descriptor/blob
    error propagates and aborts analysis; it never falls through to the inline
    copy.  Old summaries have no locator and retain their legacy inline read
    contract.
    """

    storage = completed.get("result_summary_storage")
    if storage is None:
        return completed.get("result_summary", {})
    if not isinstance(storage, Mapping):
        raise CampaignIntegrityError("Invalid result_summary_storage record.")
    storage_format = storage.get("format")
    if storage_format == "cas_reference":
        reference_path = storage.get("path")
        if not isinstance(reference_path, str) or not reference_path:
            raise CampaignIntegrityError(
                "CAS result summary is missing its explicit reference path."
            )
        stored = campaign.read_json_artifact(reference_path=reference_path)
        inline = completed.get("result_summary", {})
        if hash_json(stored) != hash_json(inline):
            raise CampaignIntegrityError(
                "CAS result summary does not match the completion summary."
            )
        return stored
    if storage_format == "legacy_inline":
        if storage.get("path") is not None:
            raise CampaignIntegrityError(
                "Legacy inline result summary must not declare an artifact path."
            )
        return completed.get("result_summary", {})
    raise CampaignIntegrityError(
        f"Unsupported result summary storage format: {storage_format!r}"
    )


def _flow_record(
    case_id: str,
    parameters: Mapping[str, Any],
    *,
    outcome_status: str,
    valid_completed: bool,
    error_type: str | None = None,
    error_message: Any = None,
) -> dict[str, Any]:
    identity = _derived_record_identity(parameters, case_id=case_id)
    mode = str(parameters.get("run_mode") or "")
    failed_or_invalid = outcome_status in {
        "failed",
        "failed_timeout",
        "completed_invalid",
    }
    return {
        "case_id": case_id,
        **identity,
        "dataset_hash": parameters.get("dataset_hash"),
        "scenario_id": parameters.get("scenario_id"),
        "run_mode": parameters.get("run_mode"),
        "repeat": parameters.get("repeat"),
        "treatment_id": parameters.get("treatment_id"),
        "analysis_treatment_id": parameters.get(
            "analysis_treatment_id",
            parameters.get("treatment_id"),
        ),
        "treatment_family": parameters.get("treatment_family"),
        "analysis_family": parameters.get(
            "analysis_family",
            parameters.get("treatment_family"),
        ),
        "analysis_block_id": parameters.get("analysis_block_id"),
        "event_input_hash": parameters.get("event_input_hash"),
        "initial_plan_block_id": parameters.get("initial_plan_block_id"),
        "outcome_status": outcome_status,
        "valid_completed": valid_completed,
        "failed_or_timeout": failed_or_invalid,
        "llm_fallback_or_failed": (
            mode in {"fast_real", "full_real"} and failed_or_invalid
        ),
        "timeout": outcome_status == "failed_timeout",
        "error_type": error_type,
        "error_message": error_message,
        "executed_independently": True,
    }


def _derived_record_identity(
    record: Mapping[str, Any],
    *,
    case_id: str,
) -> dict[str, str]:
    """Return stable identities for both new and legacy campaign records."""

    scenario_cluster_id = str(record.get("scenario_cluster_id") or "")
    if not scenario_cluster_id:
        scenario_cluster_id = hash_json(
            {
                "scenario_id": record.get("scenario_id"),
                "dataset_hash": record.get("dataset_hash"),
            }
        )
    mode_repeat_pair_id = str(record.get("mode_repeat_pair_id") or "")
    if not mode_repeat_pair_id:
        mode_repeat_pair_id = hash_json(
            {
                "scenario_cluster_id": scenario_cluster_id,
                "analysis_treatment_id": record.get(
                    "analysis_treatment_id",
                    record.get("treatment_id"),
                ),
                "repeat": record.get("repeat"),
            }
        )
    run_record_id = str(record.get("run_record_id") or "")
    if not run_record_id:
        run_record_id = hash_json(
            {
                "mode_repeat_pair_id": mode_repeat_pair_id,
                "run_mode": record.get("run_mode"),
            }
        )
    return {
        "scenario_cluster_id": scenario_cluster_id,
        "mode_repeat_pair_id": mode_repeat_pair_id,
        "run_record_id": run_record_id,
    }


def aggregate_scenario_clusters(
    cases: Sequence[Mapping[str, Any]],
    flow: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    fail_on_deterministic_divergence: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Collapse technical repeats into one scenario-level inferential unit.

    Raw run records remain untouched for reliability denominators.  A cluster
    enters continuous inference only when every registered repeat is valid.  A
    real-LLM fallback, invalid completion, timeout, failure, or nonterminal run
    therefore cannot be hidden by successful sibling repeats.
    """

    case_groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    flow_groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    for item in cases:
        case_groups[_cluster_treatment_key(item)].append(item)
    for item in flow:
        flow_groups[_cluster_treatment_key(item)].append(item)

    aggregated: list[dict[str, Any]] = []
    cluster_flow: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    metric_names = tuple(dict.fromkeys((*metrics, *BINARY_METRICS)))

    for key, raw_flow_group in sorted(
        flow_groups.items(), key=lambda item: str(item[0])
    ):
        scenario_cluster_id, mode, family, treatment = key
        deduplicated_flow = _deduplicate_run_records(raw_flow_group)
        raw_case_group = case_groups.get(key, [])
        valid_by_run_id = {
            str(item.get("run_record_id") or item.get("case_id")): item
            for item in raw_case_group
        }
        valid_records = [
            valid_by_run_id[run_id]
            for run_id in sorted(valid_by_run_id)
        ]
        registered_count = len(deduplicated_flow)
        valid_count = len(valid_records)
        failed_records = [
            item
            for item in deduplicated_flow
            if item.get("valid_completed") is not True
        ]
        failed_count = len(failed_records)
        llm_failure_count = sum(
            item.get("llm_fallback_or_failed") is True
            for item in deduplicated_flow
        )
        repeats = sorted(
            {
                int(item.get("repeat"))
                for item in deduplicated_flow
                if _is_number(item.get("repeat"))
            }
        )
        fingerprints = sorted(
            {
                (
                    str(item.get("planning_plan_fingerprint") or ""),
                    str(item.get("simulation_final_plan_fingerprint") or ""),
                )
                for item in valid_records
            }
        )
        deterministic_divergence = (
            mode == "deterministic"
            and registered_count > 1
            and len(fingerprints) > 1
        )
        if deterministic_divergence and fail_on_deterministic_divergence:
            raise CampaignIntegrityError(
                "Deterministic repeat fingerprints diverged for scenario cluster "
                f"{scenario_cluster_id}, family {family}, treatment {treatment}."
            )
        inference_eligible = (
            registered_count > 0
            and valid_count == registered_count
            and failed_count == 0
            and not deterministic_divergence
        )
        statistical_unit_id = hash_json(
            {
                "scenario_cluster_id": scenario_cluster_id,
                "run_mode": mode,
            }
        )
        cluster_status = (
            "cluster_valid"
            if inference_eligible
            else "deterministic_fingerprint_mismatch"
            if deterministic_divergence
            else "cluster_incomplete"
        )
        cluster_row = {
            "scenario_cluster_id": scenario_cluster_id,
            "statistical_unit_id": statistical_unit_id,
            "run_mode": mode,
            "analysis_family": family,
            "analysis_treatment_id": treatment,
            "outcome_status": cluster_status,
            "valid_completed": inference_eligible,
            "registered_repeat_count": registered_count,
            "valid_repeat_count": valid_count,
            "failed_or_fallback_repeat_count": failed_count,
            "llm_fallback_or_failed_repeat_count": llm_failure_count,
            "repeat_failure_rate": (
                failed_count / registered_count if registered_count else None
            ),
            "repeat_ids": repeats,
            "run_record_ids": sorted(
                str(item.get("run_record_id") or item.get("case_id"))
                for item in deduplicated_flow
            ),
            "case_ids": sorted(
                str(item.get("case_id")) for item in deduplicated_flow
            ),
            "executed_independently": all(
                item.get("executed_independently") is not False
                for item in deduplicated_flow
            ),
            "deterministic_fingerprint_match": (
                len(fingerprints) <= 1 if mode == "deterministic" else None
            ),
        }
        cluster_flow.append(cluster_row)
        diagnostic = {
            **cluster_row,
            "planning_and_final_fingerprints": [list(item) for item in fingerprints],
            "aggregation_rule": (
                "deterministic_fingerprint_guard_then_single_cluster_unit"
                if mode == "deterministic"
                else "mean_continuous_all_repeats_and_any_adverse_binary"
            ),
        }
        diagnostics.append(diagnostic)

        if not inference_eligible:
            exclusions.append(
                {
                    "scenario_cluster_id": scenario_cluster_id,
                    "analysis_family": family,
                    "analysis_treatment_id": treatment,
                    "run_mode": mode,
                    "case_ids": cluster_row["case_ids"],
                    "reason": cluster_status,
                    "registered_repeat_count": registered_count,
                    "valid_repeat_count": valid_count,
                    "failed_or_fallback_repeat_count": failed_count,
                }
            )
            continue

        representative = dict(valid_records[0])
        representative.update(
            {
                "scenario_cluster_id": scenario_cluster_id,
                "statistical_unit_id": statistical_unit_id,
                "run_mode": mode,
                "analysis_family": family,
                "analysis_treatment_id": treatment,
                "repeat": None,
                "repeat_ids": repeats,
                "registered_repeat_count": registered_count,
                "valid_repeat_count": valid_count,
                "failed_or_fallback_repeat_count": failed_count,
                "llm_fallback_or_failed_repeat_count": llm_failure_count,
                "repeat_failure_rate": 0.0,
                "run_record_ids": cluster_row["run_record_ids"],
                "case_ids": cluster_row["case_ids"],
                "inferential_unit": "scenario_cluster",
                "repeat_aggregation_method": (
                    "deterministic_fingerprint_guard_then_mean"
                    if mode == "deterministic"
                    else "arithmetic_mean_within_scenario_mode"
                ),
            }
        )
        repeat_metric_summaries: dict[str, dict[str, Any]] = {}
        for metric in metric_names:
            raw_values = [item.get(metric) for item in valid_records]
            if metric in BINARY_METRICS:
                boolean_values = [
                    value for value in raw_values if isinstance(value, bool)
                ]
                if len(boolean_values) == valid_count:
                    representative[metric] = all(boolean_values)
                continue
            values = [
                float(value)
                for value in raw_values
                if _is_number(value) and not isinstance(value, bool)
            ]
            if len(values) != valid_count or not values:
                representative.pop(metric, None)
                continue
            representative[metric] = statistics.fmean(values)
            repeat_metric_summaries[metric] = {
                "count": len(values),
                "mean": statistics.fmean(values),
                "standard_deviation": (
                    statistics.stdev(values) if len(values) > 1 else 0.0
                ),
                "minimum": min(values),
                "maximum": max(values),
                "range": max(values) - min(values),
            }
        for target, source in SAFETY_EVENT_METRICS.items():
            representative[target] = any(
                (_number_or_none(item.get(source)) or 0.0) > 0.0
                for item in valid_records
            )
        representative["repeat_metric_summaries"] = repeat_metric_summaries
        aggregated.append(representative)

    return aggregated, cluster_flow, exclusions, diagnostics


def _cluster_treatment_key(item: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(item.get("scenario_cluster_id") or item.get("dataset_hash")),
        str(item.get("run_mode")),
        str(item.get("analysis_family") or item.get("treatment_family")),
        str(item.get("analysis_treatment_id") or item.get("treatment_id")),
    )


def _deduplicate_run_records(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Deduplicate aliases/copies without allowing success to mask failure."""

    by_id: dict[str, Mapping[str, Any]] = {}
    severity = {
        "pending": 1,
        "running": 1,
        "completed_valid": 0,
        "failed": 3,
        "failed_timeout": 4,
        "completed_invalid": 5,
    }
    for index, item in enumerate(records):
        run_id = str(item.get("run_record_id") or item.get("case_id") or index)
        current = by_id.get(run_id)
        if current is None or severity.get(
            str(item.get("outcome_status")), 2
        ) > severity.get(str(current.get("outcome_status")), 2):
            by_id[run_id] = item
    return [by_id[key] for key in sorted(by_id)]


def analyze_campaign(
    campaign_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    evidence_snapshot: str | Path | None = None,
    require_frozen: bool = False,
    metrics: Sequence[str] = DEFAULT_METRICS,
    bootstrap_samples: int = 5000,
    permutation_samples: int = 20000,
    random_seed: int = 20260731,
) -> dict[str, Any]:
    """Create auditable flow, paired, and preregistered statistics."""

    root = Path(campaign_root).resolve()
    target = Path(output_dir).resolve() if output_dir else root / "analysis"
    target.mkdir(parents=True, exist_ok=True)
    campaign = ResearchCampaign(root)
    evidence_summary, evidence_source = _load_evidence_summary(
        campaign,
        evidence_snapshot=evidence_snapshot,
        require_frozen=require_frozen,
    )
    cases, exclusions, flow = _collect_analysis_records(
        campaign,
        evidence_summary,
    )
    analysis_plan = _bound_analysis_plan(campaign)
    replanning_integrity = audit_replanning_pair_integrity(cases)
    polluted_blocks = {
        str(item["analysis_block_id"])
        for item in replanning_integrity
        if item.get("pairing_valid") is not True
    }
    eligible_run_records = [
        item
        for item in cases
        if not (
            str(item.get("analysis_family")) == "replanning"
            and str(item.get("analysis_block_id")) in polluted_blocks
        )
    ]
    for item in cases:
        if (
            str(item.get("analysis_family")) == "replanning"
            and str(item.get("analysis_block_id")) in polluted_blocks
        ):
            exclusions.append(
                {
                    "case_id": item.get("case_id"),
                    "analysis_treatment_id": item.get(
                        "analysis_treatment_id"
                    ),
                    "reason": (
                        "replanning_pair_contamination:"
                        "initial_plan_or_event_input_mismatch"
                    ),
                }
            )

    aggregation_metrics = list(metrics)
    for comparison in analysis_plan.get("preregistered_comparisons", []):
        aggregation_metrics.extend(
            str(metric) for metric in comparison.get("outcomes", ())
        )
    aggregation_metrics.extend(
        str(rule.get("metric"))
        for rule in analysis_plan.get("noninferiority_rules", [])
        if rule.get("metric")
    )
    inferential_cases, cluster_flow, cluster_exclusions, repeat_diagnostics = (
        aggregate_scenario_clusters(
            eligible_run_records,
            flow,
            metrics=tuple(dict.fromkeys(aggregation_metrics)),
        )
    )
    flow_rows = flow_statistics(flow)
    descriptive = _descriptive_statistics(inferential_cases, metrics)
    pairwise: list[dict[str, Any]] = []
    mcnemar: list[dict[str, Any]] = []
    friedman: list[dict[str, Any]] = []
    families = sorted(
        {
            str(item.get("analysis_family"))
            for item in inferential_cases
            if item.get("analysis_family")
        }
    )
    for family in families:
        family_cases = [
            item
            for item in inferential_cases
            if item.get("analysis_family") == family
        ]
        treatments = sorted(
            {
                str(item.get("analysis_treatment_id"))
                for item in family_cases
            }
        )
        for metric in metrics:
            for left, right in itertools.combinations(treatments, 2):
                pairs = paired_values(family_cases, left, right, metric)
                if not pairs:
                    continue
                left_values = [pair[0] for pair in pairs]
                right_values = [pair[1] for pair in pairs]
                differences = [
                    right_value - left_value
                    for left_value, right_value in pairs
                ]
                wilcoxon = wilcoxon_signed_rank(differences)
                permutation = paired_permutation_test(
                    differences,
                    iterations=permutation_samples,
                    seed=random_seed,
                    resampling_unit="scenario_cluster",
                )
                ci = bootstrap_mean_difference_ci(
                    differences,
                    iterations=bootstrap_samples,
                    seed=random_seed,
                    resampling_unit="scenario_cluster",
                )
                coverage = pair_coverage(
                    cluster_flow,
                    family,
                    left,
                    right,
                    valid_pairs=len(pairs),
                )
                pairwise.append(
                    {
                        "analysis_family": family,
                        "metric": metric,
                        "left_treatment": left,
                        "right_treatment": right,
                        "pair_count": len(pairs),
                        "cluster_count": len(pairs),
                        "statistical_unit": "scenario_cluster",
                        "left_mean": statistics.fmean(left_values),
                        "right_mean": statistics.fmean(right_values),
                        "mean_difference_right_minus_left": statistics.fmean(
                            differences
                        ),
                        "median_difference_right_minus_left": statistics.median(
                            differences
                        ),
                        "bootstrap_ci_95": ci,
                        "wilcoxon": wilcoxon,
                        "permutation": permutation,
                        "paired_cohen_dz": paired_cohen_dz(differences),
                        "rank_biserial_correlation": wilcoxon[
                            "rank_biserial_correlation"
                        ],
                        "pair_coverage": coverage,
                        "analysis_class": "exploratory_all_pairs",
                    }
                )
            blocks = complete_blocks(family_cases, treatments, metric)
            if len(treatments) >= 3 and len(blocks) >= 2:
                statistic, p_value = friedman_test(blocks)
                friedman.append(
                    {
                        "analysis_family": family,
                        "metric": metric,
                        "treatments": treatments,
                        "block_count": len(blocks),
                        "cluster_count": len(blocks),
                        "statistical_unit": "scenario_cluster",
                        "statistic": statistic,
                        "p_value": p_value,
                        "kendalls_w": (
                            statistic
                            / (len(blocks) * (len(treatments) - 1))
                            if len(treatments) > 1
                            else None
                        ),
                    }
                )
        for metric in ANALYSIS_BINARY_METRICS:
            for left, right in itertools.combinations(treatments, 2):
                pairs = paired_binary_values(
                    family_cases,
                    left,
                    right,
                    metric,
                )
                if not pairs:
                    continue
                result = mcnemar_exact(pairs)
                mcnemar.append(
                    {
                        "analysis_family": family,
                        "metric": metric,
                        "left_treatment": left,
                        "right_treatment": right,
                        "pair_count": len(pairs),
                        "cluster_count": len(pairs),
                        "statistical_unit": "scenario_cluster",
                        "binary_aggregation": (
                            "any_repeat_adverse_event"
                            if metric in SAFETY_EVENT_METRICS
                            else "all_repeats_positive_success"
                        ),
                        **result,
                    }
                )

    hypotheses: list[tuple[str, float]] = []
    for index, item in enumerate(pairwise):
        hypotheses.append(
            (f"pairwise:{index}:wilcoxon", float(item["wilcoxon"]["p_value"]))
        )
        hypotheses.append(
            (f"pairwise:{index}:permutation", float(item["permutation"]["p_value"]))
        )
    for index, item in enumerate(friedman):
        hypotheses.append((f"friedman:{index}", float(item["p_value"])))
    for index, item in enumerate(mcnemar):
        hypotheses.append((f"mcnemar:{index}", float(item["p_value"])))
    adjusted = holm_adjust(hypotheses)
    for key, value in adjusted.items():
        parts = key.split(":")
        section, raw_index = parts[:2]
        test = parts[2] if len(parts) > 2 else None
        index = int(raw_index)
        if section == "pairwise":
            assert test is not None
            pairwise[index][test]["holm_adjusted_p"] = value
        elif section == "friedman":
            friedman[index]["holm_adjusted_p"] = value
        else:
            mcnemar[index]["holm_adjusted_p"] = value

    preregistered_tests = build_preregistered_tests(
        inferential_cases,
        cluster_flow,
        analysis_plan.get("preregistered_comparisons", []),
        bootstrap_samples=bootstrap_samples,
        permutation_samples=permutation_samples,
        random_seed=random_seed,
    )
    noninferiority_tests = build_noninferiority_tests(
        inferential_cases,
        cluster_flow,
        analysis_plan.get("noninferiority_rules", []),
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    llm_mode_comparisons = build_llm_mode_comparisons(
        inferential_cases,
        cluster_flow,
        metrics=metrics,
        bootstrap_samples=bootstrap_samples,
        permutation_samples=permutation_samples,
        random_seed=random_seed,
    )

    report = {
        "schema_version": "3.1",
        "campaign_root": str(root),
        "campaign_id": campaign.manifest["campaign_id"],
        "valid_case_count": len(cases),
        "inferential_case_count": len(inferential_cases),
        "inferential_statistical_unit": "scenario_cluster",
        "independent_inferential_statistical_unit_count": len(
            {
                str(item.get("statistical_unit_id"))
                for item in inferential_cases
                if item.get("statistical_unit_id")
            }
        ),
        "independent_valid_run_record_count": len(
            {
                str(item.get("run_record_id"))
                for item in cases
                if item.get("run_record_id")
            }
        ),
        "independent_registered_run_record_count": len(
            {
                str(item.get("run_record_id"))
                for item in flow
                if item.get("run_record_id")
            }
        ),
        "evidence_alias_record_count": sum(
            item.get("executed_independently") is False for item in flow
        ),
        "excluded_case_count": len(exclusions),
        "excluded_cluster_count": len(cluster_exclusions),
        "registered_case_count": len(flow),
        "missing_group_policy": (
            "All registered cases enter flow/failure denominators. Continuous "
            "tests use complete valid pairs only; missing/failed pairs are "
            "reported and never imputed."
        ),
        "real_llm_policy": (
            "fast_real/full_real cases require real_run_valid=true; mock and "
            "fallback cases are never counted as real. Repeats are aggregated "
            "within scenario and mode; any failed/fallback repeat keeps the "
            "cluster out of continuous inference and remains in failure rates."
        ),
        "repeat_aggregation": repeat_diagnostics,
        "cluster_flow": cluster_flow,
        "descriptive": descriptive,
        "case_flow": flow_rows,
        "pairwise_tests": pairwise,
        "preregistered_tests": preregistered_tests,
        "noninferiority_tests": noninferiority_tests,
        "llm_mode_comparisons": llm_mode_comparisons,
        "friedman_tests": friedman,
        "mcnemar_tests": mcnemar,
        "replanning_pair_integrity": replanning_integrity,
        "replanning_polluted_block_count": len(polluted_blocks),
        "exclusions": exclusions,
        "cluster_exclusions": cluster_exclusions,
        "evidence_source": evidence_source,
        "analysis_plan": analysis_plan,
        "analysis_plan_hash": analysis_plan["analysis_plan_hash"],
        "analysis_parameters": {
            "metrics": list(metrics),
            "bootstrap_samples": bootstrap_samples,
            "permutation_samples": permutation_samples,
            "random_seed": random_seed,
        },
    }
    analysis_plan_path = target / "analysis_plan.json"
    cases_path = target / "valid_cases.csv"
    inferential_units_path = target / "inferential_units.csv"
    flow_path = target / "case_flow.csv"
    cluster_flow_path = target / "cluster_flow.csv"
    repeat_diagnostics_path = target / "repeat_aggregation.csv"
    exclusions_path = target / "excluded_cases.csv"
    descriptive_path = target / "descriptive_statistics.csv"
    pairwise_path = target / "paired_tests.csv"
    preregistered_path = target / "preregistered_tests.csv"
    noninferiority_path = target / "noninferiority_tests.csv"
    llm_mode_comparisons_path = target / "llm_mode_comparisons.csv"
    replanning_integrity_path = target / "replanning_pair_integrity.csv"
    report_path = target / "analysis_report.json"
    report_checksum_path = target / "analysis_report.sha256.json"
    artifact_manifest_path = target / "analysis_artifact_manifest.json"
    artifact_manifest_checksum_path = (
        target / "analysis_artifact_manifest.sha256.json"
    )
    _write_json(analysis_plan_path, analysis_plan)
    _write_csv(cases_path, cases)
    _write_csv(inferential_units_path, inferential_cases)
    _write_csv(flow_path, flow)
    _write_csv(cluster_flow_path, cluster_flow)
    _write_csv(repeat_diagnostics_path, repeat_diagnostics)
    _write_csv(exclusions_path, exclusions)
    _write_csv(descriptive_path, descriptive)
    _write_csv(pairwise_path, [_flatten_test(item) for item in pairwise])
    _write_csv(
        preregistered_path,
        [_flatten_test(item) for item in preregistered_tests],
    )
    _write_csv(
        noninferiority_path,
        [_flatten_test(item) for item in noninferiority_tests],
    )
    _write_csv(
        llm_mode_comparisons_path,
        [_flatten_test(item) for item in llm_mode_comparisons],
    )
    _write_csv(replanning_integrity_path, replanning_integrity)
    report["artifacts"] = {
        "analysis_plan_json": _artifact(analysis_plan_path),
        "valid_cases_csv": _artifact(cases_path),
        "inferential_units_csv": _artifact(inferential_units_path),
        "case_flow_csv": _artifact(flow_path),
        "cluster_flow_csv": _artifact(cluster_flow_path),
        "repeat_aggregation_csv": _artifact(repeat_diagnostics_path),
        "excluded_cases_csv": _artifact(exclusions_path),
        "descriptive_statistics_csv": _artifact(descriptive_path),
        "paired_tests_csv": _artifact(pairwise_path),
        "preregistered_tests_csv": _artifact(preregistered_path),
        "noninferiority_tests_csv": _artifact(noninferiority_path),
        "llm_mode_comparisons_csv": _artifact(llm_mode_comparisons_path),
        "replanning_pair_integrity_csv": _artifact(
            replanning_integrity_path
        ),
        "analysis_report_json": {"path": str(report_path)},
    }
    report["analysis_artifact_manifest_path"] = str(artifact_manifest_path)
    _write_json(report_path, report)
    _write_json(
        report_checksum_path,
        {
            "artifact": str(report_path),
            "sha256": hash_file(report_path),
            "size_bytes": report_path.stat().st_size,
        },
    )
    bound_artifacts = {
        name: _artifact(path)
        for name, path in {
            "analysis_plan": analysis_plan_path,
            "valid_cases": cases_path,
            "inferential_units": inferential_units_path,
            "case_flow": flow_path,
            "cluster_flow": cluster_flow_path,
            "repeat_aggregation": repeat_diagnostics_path,
            "excluded_cases": exclusions_path,
            "descriptive_statistics": descriptive_path,
            "paired_tests": pairwise_path,
            "preregistered_tests": preregistered_path,
            "noninferiority_tests": noninferiority_path,
            "llm_mode_comparisons": llm_mode_comparisons_path,
            "replanning_pair_integrity": replanning_integrity_path,
            "analysis_report": report_path,
            "analysis_report_checksum": report_checksum_path,
        }.items()
    }
    artifact_manifest = {
        "schema_version": "analysis_artifact_manifest_v1",
        "campaign_id": campaign.manifest["campaign_id"],
        "campaign_matrix_hash": campaign.manifest["matrix_hash"],
        "analysis_plan_hash": analysis_plan["analysis_plan_hash"],
        "evidence_snapshot_sha256": evidence_source.get(
            "evidence_snapshot_sha256"
        ),
        "artifacts": bound_artifacts,
        "artifact_set_hash": hash_json(bound_artifacts),
    }
    _write_json(artifact_manifest_path, artifact_manifest)
    _write_json(
        artifact_manifest_checksum_path,
        {
            "artifact": str(artifact_manifest_path),
            "sha256": hash_file(artifact_manifest_path),
            "size_bytes": artifact_manifest_path.stat().st_size,
        },
    )
    report["analysis_report_checksum_sidecar"] = str(report_checksum_path)
    report["analysis_artifact_manifest"] = _artifact(
        artifact_manifest_path
    )
    report["analysis_artifact_manifest_checksum_sidecar"] = str(
        artifact_manifest_checksum_path
    )
    return report


def _bound_analysis_plan(campaign: ResearchCampaign) -> dict[str, Any]:
    config = campaign.manifest.get("config", {})
    raw = config.get("analysis_plan") if isinstance(config, Mapping) else None
    if isinstance(raw, Mapping) and raw:
        plan = dict(raw)
    else:
        plan = {
            "schema_version": "research_analysis_plan_v1",
            "preregistered_comparisons": [
                dict(item) for item in PREREGISTERED_COMPARISONS
            ],
            "noninferiority_rules": [
                dict(item) for item in NONINFERIORITY_RULES
            ],
            "failure_policy": (
                "All registered terminal cases enter flow/failure rates; "
                "continuous inference uses complete valid pairs."
            ),
            "multiplicity_policy": (
                "Holm correction within each preregistered statistical_family."
            ),
            "noninferiority_policy": (
                "One-sided confidence bounds; p>0.05 is never treated as "
                "evidence of noninferiority."
            ),
        }
        plan["analysis_plan_hash"] = hash_json(plan)
    stored_hash = str(plan.get("analysis_plan_hash") or "")
    payload = {
        key: value for key, value in plan.items()
        if key != "analysis_plan_hash"
    }
    if not stored_hash or hash_json(payload) != stored_hash:
        raise CampaignIntegrityError(
            "Preregistered analysis plan hash does not match its content."
        )
    return plan


def flow_statistics(
    flow: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for item in flow:
        groups[
            (
                str(item.get("analysis_family")),
                str(item.get("analysis_treatment_id")),
                str(item.get("run_mode")),
            )
        ].append(item)
    rows: list[dict[str, Any]] = []
    for (family, treatment, mode), group in sorted(groups.items()):
        registered = len(group)
        independent_records = _deduplicate_run_records(group)
        valid = sum(item.get("valid_completed") is True for item in group)
        failed = sum(item.get("outcome_status") == "failed" for item in group)
        timed_out = sum(
            item.get("outcome_status") == "failed_timeout" for item in group
        )
        invalid = sum(
            item.get("outcome_status") == "completed_invalid"
            for item in group
        )
        pending = sum(
            item.get("outcome_status") in {"pending", "running"}
            for item in group
        )
        llm_failed_or_fallback = sum(
            item.get("llm_fallback_or_failed") is True for item in group
        )
        by_cluster: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in group:
            by_cluster[
                str(item.get("scenario_cluster_id") or item.get("dataset_hash"))
            ].append(item)
        clusters_with_failure = sum(
            any(item.get("valid_completed") is not True for item in cluster)
            for cluster in by_cluster.values()
        )
        rows.append(
            {
                "analysis_family": family,
                "analysis_treatment_id": treatment,
                "run_mode": mode,
                "registered_case_count": registered,
                "independent_run_record_count": len(independent_records),
                "evidence_alias_record_count": sum(
                    item.get("executed_independently") is False for item in group
                ),
                "scenario_cluster_count": len(by_cluster),
                "scenario_clusters_with_failure_count": clusters_with_failure,
                "scenario_cluster_failure_rate": (
                    clusters_with_failure / len(by_cluster)
                    if by_cluster
                    else None
                ),
                "valid_completed_case_count": valid,
                "failed_case_count": failed,
                "timeout_case_count": timed_out,
                "invalid_completed_case_count": invalid,
                "nonterminal_case_count": pending,
                "llm_fallback_or_failed_case_count": llm_failed_or_fallback,
                "llm_fallback_or_failed_rate": (
                    llm_failed_or_fallback / registered
                    if registered and mode in {"fast_real", "full_real"}
                    else 0.0
                    if registered
                    else None
                ),
                "valid_completion_rate": valid / registered if registered else None,
                "failure_or_timeout_rate": (
                    (failed + timed_out + invalid) / registered
                    if registered
                    else None
                ),
            }
        )
    return rows


def pair_coverage(
    flow: Sequence[Mapping[str, Any]],
    analysis_family: str,
    left_treatment: str,
    right_treatment: str,
    *,
    valid_pairs: int,
) -> dict[str, Any]:
    by_key: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for item in flow:
        if str(item.get("analysis_family")) != analysis_family:
            continue
        treatment = str(item.get("analysis_treatment_id"))
        if treatment in {left_treatment, right_treatment}:
            by_key[_pairing_key(item)][treatment] = item
    registered_pair_blocks = sum(
        left_treatment in values and right_treatment in values
        for values in by_key.values()
    )
    incomplete_blocks = [
        {
            "block": list(key),
            "left_status": values.get(left_treatment, {}).get(
                "outcome_status", "not_registered"
            ),
            "right_status": values.get(right_treatment, {}).get(
                "outcome_status", "not_registered"
            ),
        }
        for key, values in sorted(by_key.items(), key=lambda item: str(item[0]))
        if not (
            left_treatment in values
            and right_treatment in values
            and values[left_treatment].get("valid_completed") is True
            and values[right_treatment].get("valid_completed") is True
        )
    ]
    return {
        "registered_pair_block_count": registered_pair_blocks,
        "valid_complete_pair_count": valid_pairs,
        "missing_or_failed_pair_count": len(incomplete_blocks),
        "valid_pair_fraction": (
            valid_pairs / registered_pair_blocks
            if registered_pair_blocks
            else None
        ),
        "incomplete_blocks": incomplete_blocks,
    }


def audit_replanning_pair_integrity(
    cases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    blocks: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for item in cases:
        if str(item.get("analysis_family")) != "replanning":
            continue
        blocks[_pairing_key(item)].append(item)
    rows: list[dict[str, Any]] = []
    for key, group in sorted(blocks.items(), key=lambda item: str(item[0])):
        fingerprints = {
            str(item.get("planning_plan_fingerprint"))
            for item in group
            if item.get("planning_plan_fingerprint")
        }
        event_hashes = {
            str(item.get("event_input_hash"))
            for item in group
            if item.get("event_input_hash")
        }
        baseline_blocks = {
            str(item.get("initial_plan_block_id"))
            for item in group
            if item.get("initial_plan_block_id")
        }
        missing_fingerprint = any(
            not item.get("planning_plan_fingerprint") for item in group
        )
        missing_event_hash = any(
            not item.get("event_input_hash") for item in group
        )
        missing_baseline_block = any(
            not item.get("initial_plan_block_id") for item in group
        )
        pairing_valid = (
            not missing_fingerprint
            and not missing_event_hash
            and not missing_baseline_block
            and len(fingerprints) == 1
            and len(event_hashes) == 1
            and len(baseline_blocks) == 1
        )
        rows.append(
            {
                "analysis_block_id": group[0].get("analysis_block_id"),
                "pairing_key": list(key),
                "treatments": sorted(
                    str(item.get("analysis_treatment_id")) for item in group
                ),
                "treatment_count": len(group),
                "comparison_possible": len(group) >= 2,
                "initial_plan_fingerprints": sorted(fingerprints),
                "event_input_hashes": sorted(event_hashes),
                "initial_plan_block_ids": sorted(baseline_blocks),
                "pairing_valid": pairing_valid,
                "rejection_reason": (
                    None
                    if pairing_valid
                    else "initial_plan_or_event_input_mismatch_or_missing"
                ),
            }
        )
    return rows


def build_preregistered_tests(
    cases: Sequence[Mapping[str, Any]],
    flow: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for comparison in comparisons:
        family = str(comparison.get("analysis_family"))
        left = str(comparison.get("left"))
        right = str(comparison.get("right"))
        family_cases = [
            item for item in cases
            if str(item.get("analysis_family")) == family
        ]
        for metric in comparison.get("outcomes", ()):
            metric_name = str(metric)
            pairs = paired_values(family_cases, left, right, metric_name)
            differences = [right_value - left_value for left_value, right_value in pairs]
            coverage = pair_coverage(
                flow,
                family,
                left,
                right,
                valid_pairs=len(pairs),
            )
            result = {
                "comparison_id": comparison.get("comparison_id"),
                "statistical_family": comparison.get("statistical_family"),
                "analysis_family": family,
                "metric": metric_name,
                "left_treatment": left,
                "right_treatment": right,
                "pair_count": len(pairs),
                "cluster_count": len(pairs),
                "statistical_unit": "scenario_cluster",
                "pair_coverage": coverage,
                "analysis_class": "preregistered_primary_or_secondary",
            }
            if pairs:
                result.update(
                    {
                        "mean_difference_right_minus_left": statistics.fmean(
                            differences
                        ),
                        "median_difference_right_minus_left": statistics.median(
                            differences
                        ),
                        "bootstrap_ci_95": bootstrap_mean_difference_ci(
                            differences,
                            iterations=bootstrap_samples,
                            seed=random_seed,
                            resampling_unit="scenario_cluster",
                        ),
                        "wilcoxon": wilcoxon_signed_rank(differences),
                        "permutation": paired_permutation_test(
                            differences,
                            iterations=permutation_samples,
                            seed=random_seed,
                            resampling_unit="scenario_cluster",
                        ),
                        "paired_cohen_dz": paired_cohen_dz(differences),
                    }
                )
            else:
                result.update(
                    {
                        "mean_difference_right_minus_left": None,
                        "median_difference_right_minus_left": None,
                        "bootstrap_ci_95": {
                            "lower": None,
                            "upper": None,
                            "method": "no_pairs",
                            "resampling_unit": "scenario_cluster",
                        },
                        "wilcoxon": {
                            "statistic": None,
                            "p_value": None,
                            "method": "no_pairs",
                        },
                        "permutation": {
                            "statistic": None,
                            "p_value": None,
                            "method": "no_pairs",
                            "resampling_unit": "scenario_cluster",
                        },
                        "paired_cohen_dz": None,
                    }
                )
            results.append(result)

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for index, item in enumerate(results):
        p_value = _number_or_none(
            item.get("permutation", {}).get("p_value")
            if isinstance(item.get("permutation"), Mapping)
            else None
        )
        if p_value is not None:
            by_family[str(item.get("statistical_family"))].append(
                (str(index), p_value)
            )
    for family, hypotheses in by_family.items():
        for raw_index, adjusted in holm_adjust(hypotheses).items():
            results[int(raw_index)]["permutation"]["holm_adjusted_p"] = adjusted
            results[int(raw_index)]["holm_family"] = family
    return results


def build_noninferiority_tests(
    cases: Sequence[Mapping[str, Any]],
    flow: Sequence[Mapping[str, Any]],
    rules: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for rule in rules:
        family = str(rule.get("analysis_family"))
        left = str(rule.get("left"))
        right = str(rule.get("right"))
        metric = str(rule.get("metric"))
        margin = float(rule.get("margin", 0.0))
        confidence = float(rule.get("confidence", 0.95))
        family_cases = [
            item for item in cases
            if str(item.get("analysis_family")) == family
        ]
        pairs = paired_values(family_cases, left, right, metric)
        differences = [right_value - left_value for left_value, right_value in pairs]
        upper = one_sided_bootstrap_upper_bound(
            differences,
            confidence=confidence,
            iterations=bootstrap_samples,
            seed=random_seed,
            resampling_unit="scenario_cluster",
        )
        noninferior = (
            upper.get("upper") is not None
            and float(upper["upper"]) <= margin
        )
        results.append(
            {
                **dict(rule),
                "pair_count": len(pairs),
                "cluster_count": len(pairs),
                "statistical_unit": "scenario_cluster",
                "mean_difference_right_minus_left": (
                    statistics.fmean(differences) if differences else None
                ),
                "one_sided_upper_confidence_bound": upper,
                "noninferior": noninferior,
                "decision": (
                    "noninferior"
                    if noninferior
                    else "inconclusive_no_complete_pairs"
                    if not pairs
                    else "noninferiority_not_demonstrated"
                ),
                "pair_coverage": pair_coverage(
                    flow,
                    family,
                    left,
                    right,
                    valid_pairs=len(pairs),
                ),
                "p_value_used_for_noninferiority": False,
            }
        )
    return results


def build_llm_mode_comparisons(
    cases: Sequence[Mapping[str, Any]],
    cluster_flow: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    bootstrap_samples: int,
    permutation_samples: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    """Compare LLM modes with one paired observation per scenario cluster.

    Evidence aliases are excluded because they are not independent executions.
    Technical repeats have already been reduced by
    :func:`aggregate_scenario_clusters` before this function is called.
    """

    llm_modes = {"mock", "fast_real", "full_real"}
    independent_cases = [
        item
        for item in cases
        if str(item.get("run_mode")) in llm_modes
        and item.get("executed_independently") is not False
    ]
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for item in independent_cases:
        groups[
            (
                str(item.get("analysis_family") or item.get("treatment_family")),
                str(
                    item.get("analysis_treatment_id")
                    or item.get("treatment_id")
                ),
            )
        ].append(item)

    results: list[dict[str, Any]] = []
    for (family, treatment), group in sorted(groups.items()):
        modes = sorted({str(item.get("run_mode")) for item in group})
        for left_mode, right_mode in itertools.combinations(modes, 2):
            for metric in metrics:
                pairs = paired_mode_values(
                    group,
                    left_mode,
                    right_mode,
                    metric,
                )
                coverage = llm_mode_pair_coverage(
                    cluster_flow,
                    family,
                    treatment,
                    left_mode,
                    right_mode,
                    valid_pairs=len(pairs),
                )
                if not pairs and coverage["registered_pair_cluster_count"] == 0:
                    continue
                differences = [right - left for left, right in pairs]
                result: dict[str, Any] = {
                    "analysis_family": family,
                    "analysis_treatment_id": treatment,
                    "metric": metric,
                    "left_mode": left_mode,
                    "right_mode": right_mode,
                    "pair_count": len(pairs),
                    "cluster_count": len(pairs),
                    "statistical_unit": "scenario_cluster",
                    "analysis_class": "llm_mode_cluster_paired",
                    "pair_coverage": coverage,
                }
                if pairs:
                    permutation = paired_permutation_test(
                        differences,
                        iterations=permutation_samples,
                        seed=random_seed,
                        resampling_unit="scenario_cluster",
                    )
                    result.update(
                        {
                            "left_mean": statistics.fmean(
                                left for left, _ in pairs
                            ),
                            "right_mean": statistics.fmean(
                                right for _, right in pairs
                            ),
                            "mean_difference_right_minus_left": (
                                statistics.fmean(differences)
                            ),
                            "median_difference_right_minus_left": (
                                statistics.median(differences)
                            ),
                            "bootstrap_ci_95": bootstrap_mean_difference_ci(
                                differences,
                                iterations=bootstrap_samples,
                                seed=random_seed,
                                resampling_unit="scenario_cluster",
                            ),
                            "wilcoxon": wilcoxon_signed_rank(differences),
                            "permutation": permutation,
                            "paired_cohen_dz": paired_cohen_dz(differences),
                        }
                    )
                else:
                    result.update(
                        {
                            "left_mean": None,
                            "right_mean": None,
                            "mean_difference_right_minus_left": None,
                            "median_difference_right_minus_left": None,
                            "bootstrap_ci_95": {
                                "lower": None,
                                "upper": None,
                                "method": "no_complete_clusters",
                                "resampling_unit": "scenario_cluster",
                            },
                            "wilcoxon": {
                                "statistic": None,
                                "p_value": None,
                                "method": "no_complete_clusters",
                            },
                            "permutation": {
                                "statistic": None,
                                "p_value": None,
                                "method": "no_complete_clusters",
                                "resampling_unit": "scenario_cluster",
                            },
                            "paired_cohen_dz": None,
                        }
                    )
                results.append(result)

            for metric in ANALYSIS_BINARY_METRICS:
                pairs = paired_mode_binary_values(
                    group,
                    left_mode,
                    right_mode,
                    metric,
                )
                if not pairs:
                    continue
                results.append(
                    {
                        "analysis_family": family,
                        "analysis_treatment_id": treatment,
                        "metric": metric,
                        "left_mode": left_mode,
                        "right_mode": right_mode,
                        "pair_count": len(pairs),
                        "cluster_count": len(pairs),
                        "statistical_unit": "scenario_cluster",
                        "analysis_class": "llm_mode_cluster_binary",
                        "binary_aggregation": (
                            "any_repeat_adverse_event"
                            if metric in SAFETY_EVENT_METRICS
                            else "all_repeats_positive_success"
                        ),
                        "mcnemar": mcnemar_exact(pairs),
                        "pair_coverage": llm_mode_pair_coverage(
                            cluster_flow,
                            family,
                            treatment,
                            left_mode,
                            right_mode,
                            valid_pairs=len(pairs),
                        ),
                    }
                )

    hypotheses = [
        (str(index), float(permutation["p_value"]))
        for index, item in enumerate(results)
        if isinstance((permutation := item.get("permutation")), Mapping)
        and _number_or_none(permutation.get("p_value")) is not None
    ]
    for raw_index, adjusted in holm_adjust(hypotheses).items():
        results[int(raw_index)]["permutation"]["holm_adjusted_p"] = adjusted
    return results


def paired_mode_values(
    cases: Sequence[Mapping[str, Any]],
    left_mode: str,
    right_mode: str,
    metric: str,
) -> list[tuple[float, float]]:
    by_cluster: dict[str, dict[str, float]] = defaultdict(dict)
    for item in cases:
        mode = str(item.get("run_mode"))
        if mode not in {left_mode, right_mode} or not _is_number(item.get(metric)):
            continue
        by_cluster[str(item.get("scenario_cluster_id"))][mode] = float(
            item[metric]
        )
    return [
        (values[left_mode], values[right_mode])
        for _, values in sorted(by_cluster.items())
        if left_mode in values and right_mode in values
    ]


def paired_mode_binary_values(
    cases: Sequence[Mapping[str, Any]],
    left_mode: str,
    right_mode: str,
    metric: str,
) -> list[tuple[bool, bool]]:
    by_cluster: dict[str, dict[str, bool]] = defaultdict(dict)
    for item in cases:
        mode = str(item.get("run_mode"))
        value = item.get(metric)
        if mode not in {left_mode, right_mode} or not isinstance(value, bool):
            continue
        by_cluster[str(item.get("scenario_cluster_id"))][mode] = value
    return [
        (values[left_mode], values[right_mode])
        for _, values in sorted(by_cluster.items())
        if left_mode in values and right_mode in values
    ]


def llm_mode_pair_coverage(
    cluster_flow: Sequence[Mapping[str, Any]],
    analysis_family: str,
    analysis_treatment_id: str,
    left_mode: str,
    right_mode: str,
    *,
    valid_pairs: int,
) -> dict[str, Any]:
    by_cluster: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for item in cluster_flow:
        if item.get("executed_independently") is False:
            continue
        if str(item.get("analysis_family")) != analysis_family:
            continue
        if str(item.get("analysis_treatment_id")) != analysis_treatment_id:
            continue
        mode = str(item.get("run_mode"))
        if mode in {left_mode, right_mode}:
            by_cluster[str(item.get("scenario_cluster_id"))][mode] = item
    registered = sum(
        left_mode in values and right_mode in values
        for values in by_cluster.values()
    )
    incomplete = [
        {
            "scenario_cluster_id": cluster_id,
            "left_status": values.get(left_mode, {}).get(
                "outcome_status", "not_registered"
            ),
            "right_status": values.get(right_mode, {}).get(
                "outcome_status", "not_registered"
            ),
        }
        for cluster_id, values in sorted(by_cluster.items())
        if not (
            left_mode in values
            and right_mode in values
            and values[left_mode].get("valid_completed") is True
            and values[right_mode].get("valid_completed") is True
        )
    ]
    return {
        "registered_pair_cluster_count": registered,
        "valid_complete_pair_cluster_count": valid_pairs,
        "missing_or_failed_pair_cluster_count": len(incomplete),
        "valid_pair_fraction": valid_pairs / registered if registered else None,
        "incomplete_clusters": incomplete,
    }


def one_sided_bootstrap_upper_bound(
    differences: Sequence[float],
    *,
    confidence: float = 0.95,
    iterations: int = 5000,
    seed: int = 20260731,
    resampling_unit: str | None = None,
) -> dict[str, Any]:
    values = [float(value) for value in differences]
    if not values:
        result = {
            "upper": None,
            "confidence": confidence,
            "method": "no_pairs",
        }
        if resampling_unit:
            result["resampling_unit"] = resampling_unit
        return result
    rng = random.Random(seed)
    count = max(1000, int(iterations))
    samples = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(count)
    )
    index = min(count - 1, max(0, math.ceil(confidence * count) - 1))
    result = {
        "upper": samples[index],
        "confidence": confidence,
        "method": "paired_percentile_bootstrap_one_sided_upper",
        "iterations": count,
        "seed": seed,
    }
    if resampling_unit:
        result["resampling_unit"] = resampling_unit
    return result


def paired_values(
    cases: Sequence[Mapping[str, Any]],
    left_treatment: str,
    right_treatment: str,
    metric: str,
) -> list[tuple[float, float]]:
    """Return strict same-scenario, same-mode, same-repeat numeric pairs."""

    by_key: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for item in cases:
        treatment = str(
            item.get("analysis_treatment_id") or item.get("treatment_id")
        )
        if treatment not in {left_treatment, right_treatment}:
            continue
        if not _is_number(item.get(metric)):
            continue
        by_key[_pairing_key(item)][treatment] = float(item[metric])
    return [
        (values[left_treatment], values[right_treatment])
        for _, values in sorted(by_key.items(), key=lambda item: str(item[0]))
        if left_treatment in values and right_treatment in values
    ]


def paired_binary_values(
    cases: Sequence[Mapping[str, Any]],
    left_treatment: str,
    right_treatment: str,
    metric: str,
) -> list[tuple[bool, bool]]:
    by_key: dict[tuple[Any, ...], dict[str, bool]] = defaultdict(dict)
    for item in cases:
        treatment = str(
            item.get("analysis_treatment_id") or item.get("treatment_id")
        )
        if treatment not in {left_treatment, right_treatment}:
            continue
        value = item.get(metric)
        if not isinstance(value, bool):
            continue
        by_key[_pairing_key(item)][treatment] = value
    return [
        (values[left_treatment], values[right_treatment])
        for _, values in sorted(by_key.items(), key=lambda item: str(item[0]))
        if left_treatment in values and right_treatment in values
    ]


def complete_blocks(
    cases: Sequence[Mapping[str, Any]],
    treatments: Sequence[str],
    metric: str,
) -> list[list[float]]:
    by_key: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for item in cases:
        treatment = str(
            item.get("analysis_treatment_id") or item.get("treatment_id")
        )
        if treatment not in treatments or not _is_number(item.get(metric)):
            continue
        by_key[_pairing_key(item)][treatment] = float(item[metric])
    return [
        [values[treatment] for treatment in treatments]
        for _, values in sorted(by_key.items(), key=lambda item: str(item[0]))
        if all(treatment in values for treatment in treatments)
    ]


def _pairing_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    statistical_unit_id = item.get("statistical_unit_id")
    if statistical_unit_id:
        return (
            statistical_unit_id,
            item.get("analysis_family") or item.get("treatment_family"),
        )
    return (
        item.get("analysis_block_id") or item.get("dataset_hash"),
        item.get("run_mode"),
        item.get("repeat"),
        item.get("analysis_family") or item.get("treatment_family"),
    )


def wilcoxon_signed_rank(differences: Sequence[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with tie-aware average ranks."""

    nonzero = [float(value) for value in differences if abs(float(value)) > 1e-15]
    if not nonzero:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "nonzero_pair_count": 0,
            "rank_biserial_correlation": 0.0,
            "method": "all_zero",
        }
    ranks = _average_ranks([abs(value) for value in nonzero])
    positive = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
    negative = sum(rank for rank, value in zip(ranks, nonzero) if value < 0)
    statistic = min(positive, negative)
    total_rank = positive + negative
    effect = (positive - negative) / total_rank if total_rank else 0.0
    n = len(nonzero)
    if n <= 20:
        absolute = [abs(value) for value in nonzero]
        observed = abs(positive - total_rank / 2)
        extreme = 0
        count = 1 << n
        for mask in range(count):
            signed_positive = sum(
                ranks[index] for index in range(n) if mask & (1 << index)
            )
            if abs(signed_positive - total_rank / 2) >= observed - 1e-12:
                extreme += 1
        p_value = extreme / count
        method = "exact_sign_enumeration_tie_aware"
    else:
        mean = n * (n + 1) / 4
        tie_counts: dict[float, int] = defaultdict(int)
        for value in (abs(value) for value in nonzero):
            tie_counts[value] += 1
        tie_term = sum(count**3 - count for count in tie_counts.values())
        variance = (
            n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
        )
        z = (
            (abs(positive - mean) - 0.5) / math.sqrt(variance)
            if variance > 0
            else 0.0
        )
        p_value = math.erfc(abs(z) / math.sqrt(2))
        method = "normal_approximation_with_tie_correction"
    return {
        "statistic": statistic,
        "p_value": min(1.0, max(0.0, p_value)),
        "nonzero_pair_count": n,
        "positive_rank_sum": positive,
        "negative_rank_sum": negative,
        "rank_biserial_correlation": effect,
        "method": method,
    }


def paired_permutation_test(
    differences: Sequence[float],
    *,
    iterations: int = 20000,
    seed: int = 20260731,
    resampling_unit: str | None = None,
) -> dict[str, Any]:
    """Two-sided paired sign-flip permutation test."""

    values = [float(value) for value in differences]
    if not values:
        result: dict[str, Any] = {
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "no_pairs",
        }
        if resampling_unit:
            result["resampling_unit"] = resampling_unit
        return result
    observed = abs(statistics.fmean(values))
    n = len(values)
    if n <= 20:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            candidate = statistics.fmean(
                value if mask & (1 << index) else -value
                for index, value in enumerate(values)
            )
            if abs(candidate) >= observed - 1e-15:
                extreme += 1
        p_value = extreme / total
        method = "exact"
        used = total
    else:
        rng = random.Random(seed)
        used = max(1000, int(iterations))
        extreme = 0
        for _ in range(used):
            candidate = statistics.fmean(
                value if rng.random() < 0.5 else -value for value in values
            )
            if abs(candidate) >= observed - 1e-15:
                extreme += 1
        p_value = (extreme + 1) / (used + 1)
        method = "monte_carlo"
    result = {
        "statistic": observed,
        "p_value": p_value,
        "method": method,
        "iterations": used,
        "seed": seed if method == "monte_carlo" else None,
    }
    if resampling_unit:
        result["resampling_unit"] = resampling_unit
    return result


def bootstrap_mean_difference_ci(
    differences: Sequence[float],
    *,
    iterations: int = 5000,
    seed: int = 20260731,
    alpha: float = 0.05,
    resampling_unit: str | None = None,
) -> dict[str, Any]:
    values = [float(value) for value in differences]
    if not values:
        result: dict[str, Any] = {
            "lower": None,
            "upper": None,
            "method": "no_pairs",
        }
        if resampling_unit:
            result["resampling_unit"] = resampling_unit
        return result
    rng = random.Random(seed)
    count = max(1000, int(iterations))
    samples = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(count)
    )
    lower_index = max(0, int((alpha / 2) * count))
    upper_index = min(count - 1, int((1 - alpha / 2) * count) - 1)
    result = {
        "lower": samples[lower_index],
        "upper": samples[upper_index],
        "confidence": 1 - alpha,
        "method": "paired_percentile_bootstrap",
        "iterations": count,
        "seed": seed,
    }
    if resampling_unit:
        result["resampling_unit"] = resampling_unit
    return result


def paired_cohen_dz(differences: Sequence[float]) -> float | None:
    values = [float(value) for value in differences]
    if len(values) < 2:
        return None
    standard_deviation = statistics.stdev(values)
    if standard_deviation == 0:
        mean = statistics.fmean(values)
        return 0.0 if mean == 0 else None
    return statistics.fmean(values) / standard_deviation


def friedman_test(blocks: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Friedman test with within-block tie correction."""

    n = len(blocks)
    k = len(blocks[0]) if blocks else 0
    if n < 2 or k < 3 or any(len(block) != k for block in blocks):
        raise ValueError("Friedman test requires >=2 complete blocks and >=3 treatments.")
    ranked = [_average_ranks(block) for block in blocks]
    rank_sums = [sum(block[index] for block in ranked) for index in range(k)]
    statistic = (
        12 / (n * k * (k + 1)) * sum(value * value for value in rank_sums)
        - 3 * n * (k + 1)
    )
    tie_total = 0
    for block in blocks:
        counts: dict[float, int] = defaultdict(int)
        for value in block:
            counts[float(value)] += 1
        tie_total += sum(count**3 - count for count in counts.values())
    correction = 1 - tie_total / (n * (k**3 - k))
    if correction > 0:
        statistic /= correction
    p_value = _chi_square_survival(statistic, k - 1)
    return statistic, p_value


def mcnemar_exact(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    left_only = sum(left and not right for left, right in pairs)
    right_only = sum(right and not left for left, right in pairs)
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(left_only, right_only)
        tail = sum(
            math.comb(discordant, index)
            for index in range(smaller + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2 * tail)
    return {
        "left_success_right_failure": left_only,
        "left_failure_right_success": right_only,
        "discordant_pair_count": discordant,
        "p_value": p_value,
        "method": "exact_binomial_two_sided",
        "matched_odds_ratio": (
            right_only / left_only
            if left_only
            else None if right_only else 1.0
        ),
        "matched_odds_ratio_infinite": bool(right_only and not left_only),
    }


def holm_adjust(hypotheses: Sequence[tuple[str, float]]) -> dict[str, float]:
    """Holm step-down family-wise error correction."""

    ordered = sorted(
        ((key, min(1.0, max(0.0, float(value)))) for key, value in hypotheses),
        key=lambda item: item[1],
    )
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, (key, p_value) in enumerate(ordered):
        candidate = min(1.0, (total - index) * p_value)
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def _descriptive_statistics(
    cases: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for item in cases:
        groups[
            (
                str(
                    item.get("analysis_family")
                    or item.get("treatment_family")
                ),
                str(
                    item.get("analysis_treatment_id")
                    or item.get("treatment_id")
                ),
                str(item.get("run_mode")),
            )
        ].append(item)
    rows: list[dict[str, Any]] = []
    for (family, treatment, mode), group in sorted(groups.items()):
        for metric in metrics:
            values = [
                float(item[metric])
                for item in group
                if _is_number(item.get(metric))
            ]
            if not values:
                continue
            rows.append(
                {
                    "analysis_family": family,
                    "analysis_treatment_id": treatment,
                    "run_mode": mode,
                    "metric": metric,
                    "statistical_unit": "scenario_cluster",
                    "count": len(values),
                    "mean": statistics.fmean(values),
                    "standard_deviation": (
                        statistics.stdev(values) if len(values) > 1 else 0.0
                    ),
                    "median": statistics.median(values),
                    "minimum": min(values),
                    "maximum": max(values),
                    "q1": _quantile(values, 0.25),
                    "q3": _quantile(values, 0.75),
                }
            )
    return rows


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(float(value) for value in values), key=lambda item: item[1])
    ranks = [0.0] * len(indexed)
    position = 0
    while position < len(indexed):
        end = position + 1
        while end < len(indexed) and indexed[end][1] == indexed[position][1]:
            end += 1
        average = (position + 1 + end) / 2
        for item_index in range(position, end):
            ranks[indexed[item_index][0]] = average
        position = end
    return ranks


def _chi_square_survival(value: float, degrees_of_freedom: int) -> float:
    if value <= 0:
        return 1.0
    return _regularized_gamma_q(degrees_of_freedom / 2, value / 2)


def _regularized_gamma_q(a: float, x: float) -> float:
    """Numerical Recipes regularized upper incomplete gamma."""

    if x < 0 or a <= 0:
        raise ValueError("gamma arguments must satisfy a>0 and x>=0")
    if x == 0:
        return 1.0
    eps = 3e-14
    tiny = 1e-300
    if x < a + 1:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(10000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * eps:
                break
        lower = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return min(1.0, max(0.0, 1 - lower))
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for index in range(1, 10000):
        an = -index * (index - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return min(
        1.0,
        max(0.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h),
    )


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not _finite_number(value):
        return None
    return float(value)


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and value is not None
        and _finite_number(value)
    )


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _flatten_test(value: Mapping[str, Any]) -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            for child_key, child in item.items():
                flattened[f"{key}.{child_key}"] = child
        else:
            flattened[key] = item
    return flattened


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, sort_keys=True)
                        if isinstance(value, (dict, list, tuple))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": hash_file(path),
        "size_bytes": path.stat().st_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze valid completed cases from one H-MARS campaign."
    )
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--evidence-snapshot",
        type=Path,
        help=(
            "Analyze the campaign's verified immutable evidence_snapshot.json "
            "without rebuilding or mutating campaign state."
        ),
    )
    parser.add_argument(
        "--require-frozen",
        action="store_true",
        help="Refuse live/unfrozen campaign analysis.",
    )
    parser.add_argument("--metric", action="append")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument("--random-seed", type=int, default=20260731)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = analyze_campaign(
        args.campaign_root,
        output_dir=args.output_dir,
        evidence_snapshot=args.evidence_snapshot,
        require_frozen=args.require_frozen,
        metrics=tuple(args.metric or DEFAULT_METRICS),
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        random_seed=args.random_seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
