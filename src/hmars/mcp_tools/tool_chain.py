"""Tool-chain runner for H-MARS MCP-style scheduling workflow."""

from __future__ import annotations

import time
from typing import Any, Callable

from hmars.mcp_tools.serialization import to_jsonable
from hmars.mcp_tools.tool_registry import ToolRegistry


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
            state = to_jsonable(warehouse_state)
            steps.append({"tool_name": "warehouse_state_override", "success": True, "error": None})
        else:
            state_result = run_step(
                "warehouse_state_tool",
                {"data_dir": data_dir, "include_state": True, "include_summary": True},
            )
            if state_result is None:
                return self._failed("warehouse_state_tool", steps, saved_paths)
            state = state_result["state"]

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
                "strategies": profile.get("strategies"),
                "max_tasks_per_robot": profile.get("max_tasks_per_robot"),
                "low_battery_threshold": profile.get("low_battery_threshold"),
                "global_load_penalty": profile.get("global_load_penalty", _sample_mrta_default(state, "global_load_penalty")),
                "local_load_penalty": profile.get("local_load_penalty"),
                "save_result": save_artifacts,
            },
        )
        if allocation_result is None:
            return self._failed("task_allocator_tool", steps, saved_paths)
        candidate_plans = allocation_result["plans"]
        deep_plans = sorted(candidate_plans, key=lambda plan: (plan.get("total_score", 0), len(plan.get("assignments", []))), reverse=True)[
            :deep_evaluation_top_k
        ]

        path_result = run_step(
            "path_planner_tool",
            {
                "plans": deep_plans,
                "robots": state["robots"],
                "tasks": wes_result["tasks"],
                "warehouse_map": state["warehouse_map"],
                "planner_name": profile.get("planner_name", "prioritized_mapf"),
                "max_time": profile.get("mapf_max_time", 200),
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
                "rules_path": "data/sample/rules.md",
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
                "context": {},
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
                    "strategies": profile.get("strategies"),
                    "max_tasks_per_robot": profile.get("max_tasks_per_robot"),
                    "low_battery_threshold": profile.get("low_battery_threshold"),
                    "global_load_penalty": profile.get("global_load_penalty", _sample_mrta_default(state, "global_load_penalty")),
                    "local_load_penalty": profile.get("local_load_penalty"),
                    "save_result": save_artifacts,
                },
            )
            if allocation_result is None:
                return self._failed("task_allocator_tool", steps, saved_paths)

        path_result = cache["path_result"]
        if "MAPF" in required:
            candidate_plans = allocation_result["plans"]
            top_k = max(1, int(profile.get("deep_evaluation_top_k", 5)))
            deep_plans = sorted(
                candidate_plans,
                key=lambda plan: (plan.get("total_score", 0), len(plan.get("assignments", []))),
                reverse=True,
            )[:top_k]
            path_result = run_step(
                "path_planner_tool",
                {
                    "plans": deep_plans,
                    "robots": state["robots"],
                    "tasks": wes_result["tasks"],
                    "warehouse_map": state["warehouse_map"],
                    "planner_name": profile.get("planner_name", "prioritized_mapf"),
                    "max_time": profile.get("mapf_max_time", 200),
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
                    "rules_path": "data/sample/rules.md",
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
                "context": {},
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
            "best_plan_id": game_result.get("summary", {}).get("best_plan_id"),
            "best_strategy": game_result.get("summary", {}).get("best_strategy"),
            "best_score": game_result.get("summary", {}).get("best_score"),
            "optimization_round": optimization_round,
            "optimization_profile": profile,
            "saved_paths": saved_paths,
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
