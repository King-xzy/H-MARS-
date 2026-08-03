"""Tests for research-safe candidate preselection and dataset-local rules."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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
