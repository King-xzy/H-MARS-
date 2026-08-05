"""Tests for research-safe candidate preselection and dataset-local rules."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from hmars.mcp_tools.game_scoring_tool import GameScoringTool
from hmars.mcp_tools.tool_chain import (
    ToolChainRunner,
    _apply_structural_actions,
    _select_deep_candidates,
)
from hmars.orchestration.optimization_scope import OptimizationScope


def _candidate(
    plan_id: str,
    strategy: str,
    fingerprint: str,
    *,
    assigned: int,
    unassigned: int,
    utility: float,
) -> dict:
    return {
        "plan_id": plan_id,
        "strategy_name": strategy,
        "assignments": [
            {"task_id": f"t{index}", "robot_id": f"r{index % 2}"}
            for index in range(assigned)
        ],
        "metrics": {
            "actual_strategy": strategy,
            "assignment_fingerprint": fingerprint,
            "assigned_task_count": assigned,
            "unassigned_task_count": unassigned,
            "average_assignment_score": utility,
        },
    }


def test_candidate_preselection_is_not_simple_total_score_top_k() -> None:
    candidates = [
        _candidate("unsafe-high-score", "a", "a" * 64, assigned=9, unassigned=1, utility=0.99),
        _candidate("complete-balanced", "b", "b" * 64, assigned=10, unassigned=0, utility=0.70),
        _candidate("complete-efficient", "c", "c" * 64, assigned=10, unassigned=0, utility=0.80),
        _candidate("duplicate-efficient", "fallback", "c" * 64, assigned=10, unassigned=0, utility=0.80),
    ]

    selected, audit = _select_deep_candidates(
        candidates,
        top_k=2,
        evaluate_all=False,
    )

    assert {item["plan_id"] for item in selected} == {
        "complete-balanced",
        "complete-efficient",
    }
    assert audit["mode"] == "hard_feasible_pareto_diverse"
    assert audit["duplicate_assignments"][0]["plan_id"] == "duplicate-efficient"


def test_research_evaluate_all_keeps_all_unique_structural_candidates() -> None:
    candidates = [
        _candidate("a", "a", "a" * 64, assigned=10, unassigned=0, utility=0.9),
        _candidate("b", "b", "b" * 64, assigned=9, unassigned=1, utility=0.5),
        _candidate("b-copy", "fallback", "b" * 64, assigned=9, unassigned=1, utility=0.5),
    ]

    selected, audit = _select_deep_candidates(
        candidates,
        top_k=1,
        evaluate_all=True,
    )

    assert [item["plan_id"] for item in selected] == ["a", "b"]
    assert audit["mode"] == "all_unique_candidates"


class _RecordingRegistry:
    def __init__(self):
        self.payloads = {}
        self.plan = {
            "plan_id": "p1",
            "strategy_name": "test",
            "assignments": [],
            "metrics": {
                "assigned_task_count": 0,
                "unassigned_task_count": 0,
                "assignment_fingerprint": "a" * 64,
            },
        }

    def run_tool(self, name, payload, context=None):
        self.payloads[name] = payload
        results = {
            "task_allocator_tool": {
                "plans": [self.plan],
                "summary": {},
            },
            "path_planner_tool": {
                "path_planned_plans": [self.plan],
                "summary": {},
            },
            "traffic_analysis_tool": {
                "analyzed_plans": [self.plan],
                "summary": {},
            },
            "charging_scheduler_tool": {
                "analyzed_plans": [self.plan],
                "summary": {},
            },
            "rule_rag_tool": {
                "checked_plans": [self.plan],
                "rule_check_results": [],
                "summary": {},
            },
            "game_scoring_tool": {
                "best_plan": self.plan,
                "scored_plans": [self.plan],
                "summary": {},
            },
        }
        return SimpleNamespace(success=True, error=None, result=results[name])

    def list_tools(self):
        return []

    def save_logs(self):
        return "tool-log.json"


class _ScoringContextRegistry:
    """Preserve deterministic stages while exercising the real scoring tool."""

    def __init__(self, plan: dict):
        self.plan = deepcopy(plan)
        self.payload_history: dict[str, list[dict]] = {}
        self.scoring_tool = GameScoringTool()

    def run_tool(self, name, payload, context=None):
        self.payload_history.setdefault(name, []).append(deepcopy(payload))
        if name == "game_scoring_tool":
            return self.scoring_tool.run(payload, context)
        results = {
            "task_allocator_tool": {
                "plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "path_planner_tool": {
                "path_planned_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "traffic_analysis_tool": {
                "analyzed_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "charging_scheduler_tool": {
                "analyzed_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "rule_rag_tool": {
                "checked_plans": [deepcopy(self.plan)],
                "rule_check_results": [],
                "summary": {},
            },
        }
        return SimpleNamespace(success=True, error=None, result=results[name])

    def list_tools(self):
        return []

    def save_logs(self):
        return "tool-log.json"


def _scoring_context_fixture() -> tuple[dict, list[dict], dict]:
    task = {
        "task_id": "task-1",
        "order_id": "order-1",
        "pickup_location": {"x": 1, "y": 0},
        "delivery_location": {"x": 2, "y": 0},
        "required_payload": 1,
        "priority": 1,
        "deadline": 20,
    }
    state = {
        "warehouse_map": {
            "width": 5,
            "height": 5,
            "obstacles": [],
            "narrow_aisles": [],
            "workstations": [],
            "delivery_points": [{"x": 2, "y": 0}],
            "charging_zones": [{"x": 4, "y": 4}],
            "congestion_zones": [],
        },
        "orders": [],
        "robots": [
            {
                "robot_id": "robot-1",
                "position": {"x": 0, "y": 0},
                "battery": 80,
                "max_payload": 10,
            }
        ],
        "shelves": [],
        "chargers": [
            {
                "charger_id": "charger-1",
                "position": {"x": 4, "y": 4},
                "charging_rate": 2,
            }
        ],
        "items": [],
        "events": [],
        "rules": [],
    }
    wave = {
        "wave_id": "wave-1",
        "tasks": [task],
        "strategy": "test",
        "created_time": 0,
    }
    plan = {
        "plan_id": "context-plan",
        "strategy_name": "test",
        "assignments": [
            {
                "task_id": "task-1",
                "order_id": "order-1",
                "robot_id": "robot-1",
                "planned_start_time": 0,
                "planned_end_time": 2,
                "path": {
                    "robot_id": "robot-1",
                    "path": [
                        {"t": 0, "position": {"x": 0, "y": 0}},
                        {"t": 1, "position": {"x": 1, "y": 0}},
                        {"t": 2, "position": {"x": 2, "y": 0}},
                    ],
                    "distance": 2,
                    "estimated_time": 2,
                },
            }
        ],
        "metrics": {
            "assigned_task_count": 1,
            "unassigned_task_count": 0,
            "assignment_fingerprint": "a" * 64,
        },
        "robot_schedules": [
            {
                "robot_id": "robot-1",
                "task_sequence": ["task-1"],
                "planned_start_time": 0,
                "planned_end_time": 4,
                "charging_actions": [
                    {
                        "planned_start_time": 3,
                        "planned_end_time": 4,
                        "battery_before": 79,
                        "battery_after": 81,
                        "charging_position": {"x": 4, "y": 4},
                    }
                ],
            }
        ],
    }
    return state, [wave], plan


def test_incremental_scoring_uses_same_authoritative_context_as_full_chain() -> None:
    state, waves, plan = _scoring_context_fixture()
    registry = _ScoringContextRegistry(plan)
    runner = ToolChainRunner(registry)
    profile = {
        "save_artifacts": False,
        "charging_parameters": {
            "reserve_battery": 12,
            "safe_battery_threshold": 45,
        },
    }

    full_result = runner.run_full_scheduling_chain(
        warehouse_state=state,
        task_waves=waves,
        optimization_profile=profile,
    )
    incremental_result = runner.run_incremental_scheduling_chain(
        optimization_profile=profile,
        scope=OptimizationScope.SCORING,
    )

    assert full_result["success"] is True
    assert incremental_result["success"] is True
    full_payload, incremental_payload = registry.payload_history["game_scoring_tool"]
    assert incremental_payload["state"] == full_payload["state"]
    assert incremental_payload["context"] == full_payload["context"]
    assert incremental_payload["context"]["energy_parameters"] == profile["charging_parameters"]

    forbidden_context_failures = {
        "validation_context_incomplete",
        "unknown_robot_assignment",
        "charging_resource_missing",
    }
    for result in (full_result, incremental_result):
        violation_codes = {
            violation.get("code")
            for scored_plan in result["scored_plans"]
            for violation in scored_plan.get("metrics", {}).get("hard_violations", [])
        }
        assert violation_codes.isdisjoint(forbidden_context_failures)


def test_full_and_incremental_mrta_mapf_pass_physical_chargers() -> None:
    """Both recomputation paths must preserve the same physical registry."""

    state, waves, _ = _scoring_context_fixture()
    registry = _RecordingRegistry()
    runner = ToolChainRunner(registry)
    profile = {"save_artifacts": False}

    full_result = runner.run_full_scheduling_chain(
        warehouse_state=state,
        task_waves=waves,
        optimization_profile=profile,
    )
    full_mrta = deepcopy(registry.payloads["task_allocator_tool"])
    full_mapf = deepcopy(registry.payloads["path_planner_tool"])
    incremental_result = runner.run_incremental_scheduling_chain(
        optimization_profile=profile,
        scope=OptimizationScope.MRTA,
    )
    incremental_mrta = registry.payloads["task_allocator_tool"]
    incremental_mapf = registry.payloads["path_planner_tool"]

    assert full_result["success"] is True
    assert incremental_result["success"] is True
    assert full_mrta["chargers"] == state["chargers"]
    assert full_mapf["chargers"] == state["chargers"]
    assert incremental_mrta["chargers"] == state["chargers"]
    assert incremental_mapf["chargers"] == state["chargers"]


def test_tool_chain_preserves_absent_versus_empty_charger_registry() -> None:
    """Legacy absence and authoritative emptiness remain distinguishable."""

    state, waves, _ = _scoring_context_fixture()
    legacy_state = deepcopy(state)
    legacy_state.pop("chargers")
    legacy_registry = _RecordingRegistry()
    legacy_result = ToolChainRunner(legacy_registry).run_full_scheduling_chain(
        warehouse_state=legacy_state,
        task_waves=waves,
        optimization_profile={"save_artifacts": False},
    )

    empty_state = deepcopy(state)
    empty_state["chargers"] = []
    empty_registry = _RecordingRegistry()
    empty_result = ToolChainRunner(empty_registry).run_full_scheduling_chain(
        warehouse_state=empty_state,
        task_waves=waves,
        optimization_profile={"save_artifacts": False},
    )

    assert legacy_result["success"] is True
    assert empty_result["success"] is True
    assert legacy_registry.payloads["task_allocator_tool"]["chargers"] is None
    assert legacy_registry.payloads["path_planner_tool"]["chargers"] is None
    assert empty_registry.payloads["task_allocator_tool"]["chargers"] == []
    assert empty_registry.payloads["path_planner_tool"]["chargers"] == []


def test_rules_path_is_bound_to_current_dataset_and_can_be_overridden() -> None:
    registry = _RecordingRegistry()
    runner = ToolChainRunner(registry)
    warehouse_state = {
        "robots": [],
        "warehouse_map": {
            "width": 1,
            "height": 1,
            "obstacles": [],
            "narrow_aisles": [],
            "workstations": [],
            "delivery_points": [],
            "charging_zones": [],
            "congestion_zones": [],
        },
    }

    runner.run_full_scheduling_chain(
        data_dir="data/independent_case",
        warehouse_state=warehouse_state,
        task_waves=[],
        optimization_profile={"save_artifacts": False},
    )
    assert Path(registry.payloads["rule_rag_tool"]["rules_path"]).as_posix().endswith(
        "data/independent_case/rules.md"
    )

    runner.run_full_scheduling_chain(
        data_dir="data/independent_case",
        warehouse_state=warehouse_state,
        task_waves=[],
        optimization_profile={
            "save_artifacts": False,
            "rules_path": "frozen/rules-v2.md",
        },
    )
    assert registry.payloads["rule_rag_tool"]["rules_path"] == "frozen/rules-v2.md"


def test_regeneration_applies_structural_action_before_mapf_and_invalidates_mrta() -> None:
    allocation = {
        "plans": [
            {
                "plan_id": "p1",
                "strategy_name": "test",
                "plan_scope": "global",
                "assignments": [
                    {
                        "task_id": "t1",
                        "order_id": "o1",
                        "robot_id": "r1",
                    }
                ],
                "task_records": [
                    {
                        "task_id": "t1",
                        "order_id": "o1",
                        "wave_id": "w1",
                        "pickup": {"x": 1, "y": 0},
                        "delivery": {"x": 2, "y": 0},
                        "deadline": 30,
                        "assigned_robot": "r1",
                    }
                ],
                "robot_schedules": [
                    {"robot_id": "r1", "task_sequence": ["t1"]},
                    {"robot_id": "r2", "task_sequence": []},
                ],
            }
        ]
    }
    state = {
        "robots": [
            {
                "robot_id": "r1",
                "position": {"x": 0, "y": 0},
                "battery": 80,
                "max_payload": 10,
                "status": "idle",
            },
            {
                "robot_id": "r2",
                "position": {"x": 3, "y": 0},
                "battery": 90,
                "max_payload": 10,
                "status": "idle",
            },
        ],
        "warehouse_map": {
            "width": 10,
            "height": 10,
            "obstacles": [],
            "narrow_aisles": [],
            "workstations": [],
            "delivery_points": [{"x": 2, "y": 0}],
            "charging_zones": [],
            "congestion_zones": [],
        },
    }
    wes = {
        "tasks": [
            {
                "task_id": "t1",
                "order_id": "o1",
                "pickup_location": {"x": 1, "y": 0},
                "delivery_location": {"x": 2, "y": 0},
                "required_payload": 1,
                "priority": 5,
                "deadline": 30,
            }
        ]
    }
    profile = {
        "structural_actions": [
            {
                "agent": "RobotResourceAgent",
                "action_type": "REASSIGN_TASK",
                "target_plan_id": "p1",
                "task_id": "t1",
                "from_robot_id": "r1",
                "to_robot_id": "r2",
                "reason": "Validated load repair.",
            }
        ],
        "low_battery_threshold": 30,
    }

    updated, report = _apply_structural_actions(
        allocation,
        profile["structural_actions"],
        state,
        wes,
        profile,
    )

    assert updated["plans"][0]["assignments"][0]["robot_id"] == "r2"
    assert report["changed_plan_ids"] == ["p1"]
    assert report["hard_validation_deferred"] is True
    assert OptimizationScope.from_profile(profile) is OptimizationScope.MRTA


def _insert_charge_structural_fixture() -> tuple[dict, dict, dict]:
    allocation = {
        "plans": [
            {
                "plan_id": "p-charge",
                "strategy_name": "test",
                "plan_scope": "global",
                "assignments": [
                    {
                        "task_id": "t-charge",
                        "order_id": "o-charge",
                        "robot_id": "r-charge",
                    }
                ],
                "task_records": [
                    {
                        "task_id": "t-charge",
                        "order_id": "o-charge",
                        "wave_id": "w-charge",
                        "pickup": {"x": 1, "y": 0},
                        "delivery": {"x": 2, "y": 0},
                        "deadline": 30,
                        "assigned_robot": "r-charge",
                    }
                ],
                "robot_schedules": [
                    {"robot_id": "r-charge", "task_sequence": ["t-charge"]}
                ],
            }
        ]
    }
    state = {
        "robots": [
            {
                "robot_id": "r-charge",
                "position": {"x": 0, "y": 0},
                "battery": 80,
                "max_payload": 10,
                "status": "idle",
            }
        ],
        "chargers": [
            {
                "charger_id": "charger-near",
                "position": {"x": 0, "y": 1},
                "charging_rate": 2,
                "status": "available",
            }
        ],
        "warehouse_map": {
            "width": 5,
            "height": 5,
            "obstacles": [],
            "narrow_aisles": [],
            "workstations": [],
            "delivery_points": [{"x": 2, "y": 0}],
            "charging_zones": [{"x": 0, "y": 1}],
            "congestion_zones": [],
        },
    }
    wes = {
        "tasks": [
            {
                "task_id": "t-charge",
                "order_id": "o-charge",
                "pickup_location": {"x": 1, "y": 0},
                "delivery_location": {"x": 2, "y": 0},
                "required_payload": 1,
                "priority": 5,
                "deadline": 30,
            }
        ]
    }
    return allocation, state, wes


def test_structural_insert_charge_uses_strict_physical_registry() -> None:
    allocation, state, wes = _insert_charge_structural_fixture()
    action = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "p-charge",
        "task_id": "t-charge",
        "robot_id": "r-charge",
        "charger_id": "charger-near",
        "charging_position": {"x": 0, "y": 1},
        "target_battery": 90,
        "reason": "Use the nearest registered reachable physical charger.",
    }

    updated, report = _apply_structural_actions(
        allocation,
        [action],
        state,
        wes,
        {"low_battery_threshold": 30},
    )

    assert report["accepted_action_count"] == 1
    assert report["rejected_action_count"] == 0
    assert report["changed_plan_ids"] == ["p-charge"]
    charge = updated["plans"][0]["robot_schedules"][0]["charging_actions"][0]
    assert charge["charger_id"] == "charger-near"
    assert charge["charging_position"] == {"x": 0, "y": 1}
    assert charge["anchor_task_id"] == "t-charge"


def test_structural_insert_charge_does_not_fall_back_to_map_zone_without_registry() -> None:
    allocation, state, wes = _insert_charge_structural_fixture()
    state["chargers"] = []
    action = {
        "agent": "ChargingResourceAgent",
        "action_type": "INSERT_CHARGE",
        "target_plan_id": "p-charge",
        "task_id": "t-charge",
        "robot_id": "r-charge",
        "charger_id": "charger-near",
        "charging_position": {"x": 0, "y": 1},
        "target_battery": 90,
        "reason": "A map marker alone is not a physical charging resource.",
    }

    updated, report = _apply_structural_actions(
        allocation,
        [action],
        state,
        wes,
        {"low_battery_threshold": 30},
    )

    assert report["accepted_action_count"] == 0
    assert report["rejected_action_count"] == 1
    assert report["changed_plan_ids"] == []
    assert report["rejected"][0]["rejected_reason"] == (
        "charging_resource_registry_empty"
    )
    assert updated["plans"][0]["robot_schedules"][0]["charging_actions"] == []
