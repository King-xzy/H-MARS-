"""Tool-chain runner for H-MARS MCP-style scheduling workflow."""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from hmars.algorithms.task_allocator import build_assignment_fingerprint
from hmars.mcp_tools.serialization import to_jsonable
from hmars.mcp_tools.planning_boundary import (
    planning_boundary_audit,
    project_planning_state,
)
from hmars.mcp_tools.tool_registry import ToolRegistry
from hmars.orchestration.optimization_action import OptimizationActionExecutor


class ToolChainRunner:
    """Run the full scheduling chain through ToolRegistry only."""

    def __init__(
        self,
        registry: ToolRegistry,
        lifecycle_callback: Callable[[str, dict[str, Any] | None], None] | None = None,
    ):
        """Create a tool-chain runner."""

        self.registry = registry
        self.lifecycle_callback = lifecycle_callback
        self._stage_cache: dict[str, Any] = {}

    def run_full_scheduling_chain(
        self,
        data_dir: str = "data/sample",
        deep_evaluation_top_k: int = 5,
        optimization_profile: dict[str, Any] | None = None,
        warehouse_state: dict[str, Any] | None = None,
        task_waves: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run warehouse state, WES, MRTA, path, traffic, charging, and game scoring tools."""

        profile = optimization_profile if isinstance(optimization_profile, dict) else {}
        deep_evaluation_top_k = max(1, int(profile.get("deep_evaluation_top_k", deep_evaluation_top_k)))
        save_artifacts = bool(profile.get("save_artifacts", True))
        run_id = profile.get("run_id")
        optimization_round = int(profile.get("optimization_round", 0) or 0)
        steps: list[dict[str, Any]] = []
        saved_paths: dict[str, str | None] = {}

        def run_step(name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
            started = time.perf_counter()
            output = self.registry.run_tool(name, payload, context={"request_id": "full_scheduling_chain"})
            duration = time.perf_counter() - started
            if self.lifecycle_callback is not None:
                self.lifecycle_callback(
                    "tool_completed",
                    {"tool_name": name, "duration_seconds": duration, "optimization_round": optimization_round},
                )
            steps.append({"tool_name": name, "success": output.success, "error": output.error})
            if not output.success:
                return None
            result = output.result or {}
            if result.get("saved_path"):
                saved_paths[name] = result.get("saved_path")
            return result

        if warehouse_state is not None:
            state = project_planning_state(warehouse_state)
            steps.append({"tool_name": "warehouse_state_override", "success": True, "error": None})
        else:
            state_result = run_step(
                "warehouse_state_tool",
                {
                    "data_dir": data_dir,
                    "include_state": True,
                    "include_summary": True,
                    "include_events": False,
                },
            )
            if state_result is None:
                return self._failed("warehouse_state_tool", steps, saved_paths)
            state = project_planning_state(state_result["state"])

        if task_waves is not None:
            waves = to_jsonable(task_waves)
            wes_result = {
                "waves": waves,
                "tasks": [task for wave in waves for task in wave.get("tasks", [])],
            }
            steps.append({"tool_name": "wes_runtime_override", "success": True, "error": None})
        else:
            wes_result = run_step("wes_tool", {"state": state, "current_time": 0, "save_result": save_artifacts})
            if wes_result is None:
                return self._failed("wes_tool", steps, saved_paths)
            if self.lifecycle_callback is not None and optimization_round == 0:
                self.lifecycle_callback("wes_done", {"task_count": len(wes_result.get("tasks", []))})

        allocation_result = run_step(
            "task_allocator_tool",
            {
                "waves": wes_result["waves"],
                "robots": state["robots"],
                "warehouse_map": state["warehouse_map"],
                "chargers": (
                    state.get("chargers") if "chargers" in state else None
                ),
                "strategies": profile.get("strategies"),
                "max_tasks_per_robot": profile.get("max_tasks_per_robot"),
                "low_battery_threshold": profile.get("low_battery_threshold"),
                "global_load_penalty": profile.get("global_load_penalty", _sample_mrta_default(state, "global_load_penalty")),
                "local_load_penalty": profile.get("local_load_penalty"),
                "enforce_global_task_capacity": profile.get(
                    "enforce_global_task_capacity", False
                ),
                "enable_ortools": profile.get("enable_ortools"),
                "strict_solver": profile.get("strict_solver", False),
                "ortools_max_solve_seconds": profile.get("ortools_max_solve_seconds"),
                "save_result": save_artifacts,
            },
        )
        if allocation_result is None:
            return self._failed("task_allocator_tool", steps, saved_paths)
        allocation_result, structural_action_report = _apply_structural_actions(
            allocation_result,
            profile.get("structural_actions", []),
            state,
            wes_result,
            profile,
        )
        candidate_plans = allocation_result["plans"]
        deep_plans, candidate_preselection = _select_deep_candidates(
            candidate_plans,
            deep_evaluation_top_k,
            evaluate_all=bool(profile.get("evaluate_all_candidates", False)),
        )

        path_result = run_step(
            "path_planner_tool",
            {
                "plans": deep_plans,
                "robots": state["robots"],
                "tasks": wes_result["tasks"],
                "warehouse_map": state["warehouse_map"],
                "chargers": (
                    state.get("chargers") if "chargers" in state else None
                ),
                "planner_name": profile.get("planner_name", "prioritized_mapf"),
                "max_time": profile.get("mapf_max_time", 200),
                "movement_energy_rate_per_edge": profile.get(
                    "movement_energy_rate_per_edge",
                    0.2,
                ),
                "save_result": save_artifacts,
            },
        )
        if path_result is None:
            return self._failed("path_planner_tool", steps, saved_paths)

        traffic_result = run_step(
            "traffic_analysis_tool",
            {"plans": path_result["path_planned_plans"], "state": state, "tasks": wes_result["tasks"], "parameters": profile.get("traffic_parameters", {}), "save_result": save_artifacts},
        )
        if traffic_result is None:
            return self._failed("traffic_analysis_tool", steps, saved_paths)

        charging_result = run_step(
            "charging_scheduler_tool",
            {"plans": traffic_result["analyzed_plans"], "state": state, "tasks": wes_result["tasks"], "parameters": profile.get("charging_parameters", {}), "save_result": save_artifacts},
        )
        if charging_result is None:
            return self._failed("charging_scheduler_tool", steps, saved_paths)

        rule_result = run_step(
            "rule_rag_tool",
            {
                "plans": charging_result["analyzed_plans"],
                "state": state,
                "tasks": wes_result["tasks"],
                "rules_path": str(
                    profile.get("rules_path") or Path(data_dir) / "rules.md"
                ),
                "top_k": 5,
                "save_result": save_artifacts,
            },
        )
        if rule_result is None:
            return self._failed("rule_rag_tool", steps, saved_paths)

        game_result = run_step(
            "game_scoring_tool",
            {
                "plans": rule_result["checked_plans"],
                "tasks": wes_result["tasks"],
                "state": state,
                "context": {
                    "energy_parameters": profile.get(
                        "charging_parameters", {}
                    ),
                },
                "scoring_weights": profile.get("scoring_weights", {}),
                "run_id": run_id,
                "optimization_round": optimization_round,
                "save_result": save_artifacts,
            },
        )
        if game_result is None:
            return self._failed("game_scoring_tool", steps, saved_paths)

        self._stage_cache = {
            "state": state,
            "wes_result": wes_result,
            "allocation_result": allocation_result,
            "path_result": path_result,
            "traffic_result": traffic_result,
            "charging_result": charging_result,
            "rule_result": rule_result,
            "game_result": game_result,
        }

        tool_log_path = self.registry.save_logs()
        summary = {
            "tool_count": len(self.registry.list_tools()),
            "executed_step_count": len(steps),
            "wes_task_count": len(wes_result.get("tasks", [])),
            "wes_wave_count": len(wes_result.get("waves", [])),
            "candidate_plan_count": len(candidate_plans),
            "deep_evaluated_plan_count": len(deep_plans),
            "candidate_preselection": candidate_preselection,
            "structural_action_report": structural_action_report,
            "rule_checked_plan_count": rule_result["summary"].get("checked_plan_count", 0),
            "total_rule_violation_count": rule_result["summary"].get("total_rule_violation_count", 0),
            "average_rule_compliance_score": rule_result["summary"].get("average_compliance_score", 0.0),
            "rule_rag_saved_path": rule_result.get("saved_path"),
            "best_plan_id": game_result["summary"].get("best_plan_id"),
            "best_strategy": game_result["summary"].get("best_strategy"),
            "best_score": game_result["summary"].get("best_score"),
            "optimization_round": optimization_round,
            "optimization_profile": profile,
            "saved_paths": saved_paths,
            "planning_boundary": planning_boundary_audit(),
        }
        return {
            "success": True,
            "steps": steps,
            "best_plan": game_result.get("best_plan"),
            "tasks": wes_result.get("tasks", []),
            "game_scoring_summary": game_result.get("summary", {}),
            "scored_plans": game_result.get("scored_plans", []),
            "rule_rag_summary": rule_result.get("summary", {}),
            "rule_check_results": rule_result.get("rule_check_results", []),
            "summary": summary,
            "tool_log_path": tool_log_path,
            "rule_rag_result_path": rule_result.get("saved_path"),
            "game_scoring_result_path": game_result.get("saved_path"),
            "structural_action_report": structural_action_report,
            "planning_boundary": planning_boundary_audit(),
        }

    def cache_snapshot(self) -> dict[str, Any]:
        """Return an isolated snapshot used to roll back rejected rounds."""

        return dict(self._stage_cache)

    def restore_cache(self, snapshot: dict[str, Any]) -> None:
        """Restore the last accepted computational stage cache."""

        self._stage_cache = dict(snapshot)

    def run_incremental_scheduling_chain(
        self,
        optimization_profile: dict[str, Any],
        scope,
        data_dir: str = "data/sample",
    ) -> dict[str, Any]:
        """Recompute only stages invalidated by the optimization parameter patch."""

        from hmars.orchestration.optimization_scope import OptimizationScope

        selected_scope = scope if isinstance(scope, OptimizationScope) else OptimizationScope(str(scope))
        required = set(selected_scope.stages)
        cache = dict(self._stage_cache)
        required_cache = {"state", "wes_result", "allocation_result", "path_result", "traffic_result", "charging_result", "rule_result"}
        if not required_cache.issubset(cache):
            result = self.run_full_scheduling_chain(
                data_dir=data_dir,
                deep_evaluation_top_k=int(optimization_profile.get("deep_evaluation_top_k", 5)),
                optimization_profile=optimization_profile,
            )
            result.setdefault("summary", {})["incremental_fallback"] = "missing_stage_cache"
            return result

        profile = optimization_profile
        save_artifacts = bool(profile.get("save_artifacts", True))
        run_id = profile.get("run_id")
        optimization_round = int(profile.get("optimization_round", 0) or 0)
        state = cache["state"]
        wes_result = cache["wes_result"]
        steps: list[dict[str, Any]] = []
        saved_paths: dict[str, str | None] = {}

        def run_step(name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
            started = time.perf_counter()
            output = self.registry.run_tool(name, payload, context={"request_id": "incremental_scheduling_chain"})
            duration = time.perf_counter() - started
            if self.lifecycle_callback is not None:
                self.lifecycle_callback(
                    "tool_completed",
                    {"tool_name": name, "duration_seconds": duration, "optimization_round": optimization_round},
                )
            steps.append({"tool_name": name, "success": output.success, "error": output.error})
            if not output.success:
                return None
            result = output.result or {}
            if result.get("saved_path"):
                saved_paths[name] = result.get("saved_path")
            return result

        allocation_result = cache["allocation_result"]
        if "MRTA" in required:
            allocation_result = run_step(
                "task_allocator_tool",
                {
                    "waves": wes_result["waves"],
                    "robots": state["robots"],
                    "warehouse_map": state["warehouse_map"],
                    "chargers": (
                        state.get("chargers") if "chargers" in state else None
                    ),
                    "strategies": profile.get("strategies"),
                    "max_tasks_per_robot": profile.get("max_tasks_per_robot"),
                    "low_battery_threshold": profile.get("low_battery_threshold"),
                    "global_load_penalty": profile.get("global_load_penalty", _sample_mrta_default(state, "global_load_penalty")),
                    "local_load_penalty": profile.get("local_load_penalty"),
                    "enforce_global_task_capacity": profile.get(
                        "enforce_global_task_capacity", False
                    ),
                    "enable_ortools": profile.get("enable_ortools"),
                    "strict_solver": profile.get("strict_solver", False),
                    "ortools_max_solve_seconds": profile.get("ortools_max_solve_seconds"),
                    "save_result": save_artifacts,
                },
            )
            if allocation_result is None:
                return self._failed("task_allocator_tool", steps, saved_paths)

        allocation_result, structural_action_report = _apply_structural_actions(
            allocation_result,
            profile.get("structural_actions", []),
            state,
            wes_result,
            profile,
        )

        path_result = cache["path_result"]
        candidate_preselection: dict[str, Any] = {
            "mode": "cache_reused",
            "selected_plan_ids": [],
            "excluded_plan_ids": [],
        }
        if "MAPF" in required:
            candidate_plans = allocation_result["plans"]
            top_k = max(1, int(profile.get("deep_evaluation_top_k", 5)))
            deep_plans, candidate_preselection = _select_deep_candidates(
                candidate_plans,
                top_k,
                evaluate_all=bool(profile.get("evaluate_all_candidates", False)),
            )
            path_result = run_step(
                "path_planner_tool",
                {
                    "plans": deep_plans,
                    "robots": state["robots"],
                    "tasks": wes_result["tasks"],
                    "warehouse_map": state["warehouse_map"],
                    "chargers": (
                        state.get("chargers") if "chargers" in state else None
                    ),
                    "planner_name": profile.get("planner_name", "prioritized_mapf"),
                    "max_time": profile.get("mapf_max_time", 200),
                    "movement_energy_rate_per_edge": profile.get(
                        "movement_energy_rate_per_edge",
                        0.2,
                    ),
                    "save_result": save_artifacts,
                },
            )
            if path_result is None:
                return self._failed("path_planner_tool", steps, saved_paths)

        traffic_result = cache["traffic_result"]
        if "TRAFFIC" in required:
            traffic_result = run_step(
                "traffic_analysis_tool",
                {
                    "plans": path_result["path_planned_plans"],
                    "state": state,
                    "tasks": wes_result["tasks"],
                    "parameters": profile.get("traffic_parameters", {}),
                    "save_result": save_artifacts,
                },
            )
            if traffic_result is None:
                return self._failed("traffic_analysis_tool", steps, saved_paths)

        charging_result = cache["charging_result"]
        if "CHARGING" in required:
            charging_result = run_step(
                "charging_scheduler_tool",
                {
                    "plans": traffic_result["analyzed_plans"],
                    "state": state,
                    "tasks": wes_result["tasks"],
                    "parameters": profile.get("charging_parameters", {}),
                    "save_result": save_artifacts,
                },
            )
            if charging_result is None:
                return self._failed("charging_scheduler_tool", steps, saved_paths)

        rule_result = cache["rule_result"]
        if "RULE_RAG" in required:
            rule_result = run_step(
                "rule_rag_tool",
                {
                    "plans": charging_result["analyzed_plans"],
                    "state": state,
                    "tasks": wes_result["tasks"],
                    "rules_path": str(
                        profile.get("rules_path") or Path(data_dir) / "rules.md"
                    ),
                    "top_k": 5,
                    "save_result": save_artifacts,
                },
            )
            if rule_result is None:
                return self._failed("rule_rag_tool", steps, saved_paths)

        game_result = run_step(
            "game_scoring_tool",
            {
                "plans": rule_result["checked_plans"],
                "tasks": wes_result["tasks"],
                "state": state,
                "context": {
                    "energy_parameters": profile.get(
                        "charging_parameters", {}
                    ),
                },
                "scoring_weights": profile.get("scoring_weights", {}),
                "run_id": run_id,
                "optimization_round": optimization_round,
                "save_result": save_artifacts,
            },
        )
        if game_result is None:
            return self._failed("game_scoring_tool", steps, saved_paths)

        self._stage_cache = {
            "state": state,
            "wes_result": wes_result,
            "allocation_result": allocation_result,
            "path_result": path_result,
            "traffic_result": traffic_result,
            "charging_result": charging_result,
            "rule_result": rule_result,
            "game_result": game_result,
        }
        tool_log_path = self.registry.save_logs()
        candidate_plans = allocation_result.get("plans", [])
        summary = {
            "tool_count": len(self.registry.list_tools()),
            "executed_step_count": len(steps),
            "executed_stages": list(selected_scope.stages),
            "optimization_scope": selected_scope.value,
            "incremental": True,
            "wes_task_count": len(wes_result.get("tasks", [])),
            "wes_wave_count": len(wes_result.get("waves", [])),
            "candidate_plan_count": len(candidate_plans),
            "deep_evaluated_plan_count": len(game_result.get("scored_plans", [])),
            "candidate_preselection": candidate_preselection,
            "structural_action_report": structural_action_report,
            "best_plan_id": game_result.get("summary", {}).get("best_plan_id"),
            "best_strategy": game_result.get("summary", {}).get("best_strategy"),
            "best_score": game_result.get("summary", {}).get("best_score"),
            "optimization_round": optimization_round,
            "optimization_profile": profile,
            "saved_paths": saved_paths,
            "planning_boundary": planning_boundary_audit(),
        }
        return {
            "success": True,
            "steps": steps,
            "best_plan": game_result.get("best_plan"),
            "tasks": wes_result.get("tasks", []),
            "game_scoring_summary": game_result.get("summary", {}),
            "scored_plans": game_result.get("scored_plans", []),
            "rule_rag_summary": rule_result.get("summary", {}),
            "rule_check_results": rule_result.get("rule_check_results", []),
            "summary": summary,
            "tool_log_path": tool_log_path,
            "rule_rag_result_path": rule_result.get("saved_path"),
            "game_scoring_result_path": game_result.get("saved_path"),
            "structural_action_report": structural_action_report,
            "planning_boundary": planning_boundary_audit(),
        }

    def _failed(self, tool_name: str, steps: list[dict[str, Any]], saved_paths: dict[str, str | None]) -> dict[str, Any]:
        tool_log_path = self.registry.save_logs()
        return {
            "success": False,
            "chain_failed": True,
            "failed_tool_name": tool_name,
            "steps": steps,
            "best_plan": None,
            "summary": {
                "tool_count": len(self.registry.list_tools()),
                "executed_step_count": len(steps),
                "wes_task_count": 0,
                "wes_wave_count": 0,
                "candidate_plan_count": 0,
                "deep_evaluated_plan_count": 0,
                "rule_checked_plan_count": 0,
                "total_rule_violation_count": 0,
                "average_rule_compliance_score": 0.0,
                "rule_rag_saved_path": None,
                "best_plan_id": None,
                "best_strategy": None,
                "best_score": 0.0,
                "saved_paths": saved_paths,
            },
            "tool_log_path": tool_log_path,
        }


def _sample_mrta_default(state: dict[str, Any], parameter: str) -> Any:
    """Read optional dataset-specific MRTA baselines without changing global defaults."""

    warehouse_map = state.get("warehouse_map", {}) if isinstance(state, dict) else {}
    metadata = warehouse_map.get("metadata", {}) if isinstance(warehouse_map, dict) else {}
    defaults = metadata.get("mrta_defaults", {}) if isinstance(metadata, dict) else {}
    return defaults.get(parameter) if isinstance(defaults, dict) else None


def _apply_structural_actions(
    allocation_result: dict[str, Any],
    raw_actions: Any,
    state: dict[str, Any],
    wes_result: dict[str, Any],
    profile: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply schema-validated actions to allocation copies before MAPF."""

    actions = [item for item in raw_actions if isinstance(item, dict)] if isinstance(raw_actions, list) else []
    if not actions:
        return allocation_result, {
            "requested_action_count": 0,
            "accepted_action_count": 0,
            "rejected_action_count": 0,
            "changed_plan_ids": [],
            "hard_validation_deferred": False,
        }

    updated = deepcopy(allocation_result)
    executor = OptimizationActionExecutor()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    changed_plan_ids: list[str] = []
    plans = []
    for raw_plan in updated.get("plans", []):
        plan_id = str(raw_plan.get("plan_id") or "")
        targeted = [
            action
            for action in actions
            if not action.get("target_plan_id")
            or str(action.get("target_plan_id")) == plan_id
            or plan_id.startswith(f"{action.get('target_plan_id')}__opt_")
        ]
        if not targeted:
            plans.append(raw_plan)
            continue
        result = executor.apply(
            raw_plan,
            targeted,
            {
                "tasks": wes_result.get("tasks", []),
                "robots": state.get("robots", []),
                # Presence of this key selects the strict physical-resource
                # contract in OptimizationActionValidator.  An explicit empty
                # registry must fail closed rather than fall back to map zones.
                "chargers": state.get("chargers", []),
                "warehouse_map": state.get("warehouse_map"),
                "current_time": 0,
                "low_battery_threshold": profile.get("low_battery_threshold", 30.0),
            },
            validate_hard_constraints=False,
        )
        plan_dict = result.plan.model_dump(mode="json")
        if result.changed:
            changed_plan_ids.append(str(plan_dict.get("plan_id") or plan_id))
        accepted.extend(
            {**item, "applied_plan_id": plan_id}
            for item in result.accepted
        )
        rejected.extend(
            {**item, "evaluated_plan_id": plan_id}
            for item in result.rejected
        )
        plans.append(plan_dict)
    updated["plans"] = plans
    return updated, {
        "requested_action_count": len(actions),
        "accepted_action_count": len(accepted),
        "rejected_action_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "changed_plan_ids": sorted(set(changed_plan_ids)),
        "hard_validation_deferred": True,
        "validation_boundary": "full MAPF/Traffic/Charging/RuleRAG/HardConstraint/GameScoring pipeline",
    }


def _select_deep_candidates(
    candidates: list[dict[str, Any]],
    top_k: int,
    *,
    evaluate_all: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select hard-feasible, Pareto-diverse candidates without MRTA-score truncation."""

    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen_fingerprints: dict[str, str] = {}
    for candidate in candidates:
        metrics = candidate.get("metrics", {}) if isinstance(candidate.get("metrics"), dict) else {}
        fingerprint = str(
            metrics.get("assignment_fingerprint")
            or build_assignment_fingerprint(candidate.get("assignments", []))
        )
        metrics["assignment_fingerprint"] = fingerprint
        candidate["metrics"] = metrics
        if fingerprint in seen_fingerprints:
            duplicates.append(
                {
                    "plan_id": candidate.get("plan_id"),
                    "duplicate_of": seen_fingerprints[fingerprint],
                    "assignment_fingerprint": fingerprint,
                }
            )
            continue
        seen_fingerprints[fingerprint] = str(candidate.get("plan_id") or "")
        unique.append(candidate)

    if not evaluate_all and len(candidates) <= top_k:
        selected = candidates
        mode = "all_candidates_compatibility"
    elif evaluate_all or len(unique) <= top_k:
        selected = unique
        mode = "all_unique_candidates"
    else:
        hard_feasible = [
            candidate
            for candidate in unique
            if int(candidate.get("metrics", {}).get("unassigned_task_count", 0) or 0)
            == 0
        ]
        pareto_pool = hard_feasible if len(hard_feasible) >= top_k else unique
        frontier = [
            candidate
            for candidate in pareto_pool
            if not any(
                _mrta_dominates(other, candidate)
                for other in pareto_pool
                if other is not candidate
            )
        ]
        selected = sorted(frontier, key=_candidate_preselection_key)[:top_k]
        selected_ids = {str(item.get("plan_id")) for item in selected}

        # Preserve strategy diversity before filling remaining capacity.
        feasible_pool = hard_feasible
        for pool in (feasible_pool, unique):
            by_strategy: dict[str, list[dict[str, Any]]] = {}
            for candidate in sorted(pool, key=_candidate_preselection_key):
                metrics = candidate.get("metrics", {})
                strategy = str(
                    metrics.get("actual_strategy")
                    or candidate.get("strategy_name")
                )
                by_strategy.setdefault(strategy, []).append(candidate)
            for strategy in sorted(by_strategy):
                if len(selected) >= top_k:
                    break
                candidate = by_strategy[strategy][0]
                if str(candidate.get("plan_id")) not in selected_ids:
                    selected.append(candidate)
                    selected_ids.add(str(candidate.get("plan_id")))
            if len(selected) >= top_k:
                break
        for candidate in sorted(unique, key=_candidate_preselection_key):
            if len(selected) >= top_k:
                break
            if str(candidate.get("plan_id")) not in selected_ids:
                selected.append(candidate)
                selected_ids.add(str(candidate.get("plan_id")))
        mode = "hard_feasible_pareto_diverse"

    selected_ids = [str(item.get("plan_id")) for item in selected]
    excluded_ids = [
        str(item.get("plan_id"))
        for item in unique
        if str(item.get("plan_id")) not in set(selected_ids)
    ]
    for candidate in selected:
        candidate.setdefault("metrics", {})["candidate_preselection"] = mode
    return selected, {
        "mode": mode,
        "input_candidate_count": len(candidates),
        "unique_candidate_count": len(unique),
        "selected_plan_ids": selected_ids,
        "excluded_plan_ids": excluded_ids,
        "duplicate_assignments": duplicates,
        "selection_rule": (
            "all unique candidates"
            if mode in {"all_unique_candidates", "all_candidates_compatibility"}
            else "zero-unassigned candidates first, Pareto frontier, then actual-strategy diversity"
        ),
    }


def _candidate_preselection_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    metrics = candidate.get("metrics", {}) if isinstance(candidate.get("metrics"), dict) else {}
    unassigned = int(metrics.get("unassigned_task_count", 0) or 0)
    assigned = int(metrics.get("assigned_task_count", len(candidate.get("assignments", []))) or 0)
    average_utility = float(metrics.get("average_assignment_score", 0.0) or 0.0)
    load_range = float(metrics.get("load_range", 0.0) or 0.0)
    return (
        unassigned > 0,
        unassigned,
        -assigned,
        load_range,
        -average_utility,
        str(metrics.get("actual_strategy") or candidate.get("strategy_name") or ""),
        str(candidate.get("plan_id") or ""),
    )


def _mrta_dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_metrics = left.get("metrics", {}) if isinstance(left.get("metrics"), dict) else {}
    right_metrics = right.get("metrics", {}) if isinstance(right.get("metrics"), dict) else {}
    left_values = (
        -int(left_metrics.get("unassigned_task_count", 0) or 0),
        int(left_metrics.get("assigned_task_count", len(left.get("assignments", []))) or 0),
        float(left_metrics.get("average_assignment_score", 0.0) or 0.0),
        -float(left_metrics.get("load_range", 0.0) or 0.0),
    )
    right_values = (
        -int(right_metrics.get("unassigned_task_count", 0) or 0),
        int(right_metrics.get("assigned_task_count", len(right.get("assignments", []))) or 0),
        float(right_metrics.get("average_assignment_score", 0.0) or 0.0),
        -float(right_metrics.get("load_range", 0.0) or 0.0),
    )
    return all(left >= right for left, right in zip(left_values, right_values)) and any(
        left > right for left, right in zip(left_values, right_values)
    )
