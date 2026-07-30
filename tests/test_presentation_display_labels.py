"""Presentation projections must be stable and leave raw data untouched."""

from copy import deepcopy

from hmars.presentation.display_labels import (
    artifact_display,
    display_agent_name,
    display_event_name,
    display_field_name,
    display_ref,
    display_status,
    display_strategy_name,
    project_display_text,
    short_id,
)
from hmars.dashboard.components.report_view import _project_report_markdown
from hmars.dashboard.components.plan_view import _assignment_rows
from hmars.dashboard.components.run_panel import _status_history_rows


def test_stable_short_references_are_kind_specific() -> None:
    raw = "global_game_balanced__opt_r1_b25b369c"

    assert short_id(raw, "plan") == short_id(raw, "plan")
    assert short_id(raw, "plan").startswith("P-")
    assert short_id(raw, "candidate").startswith("C-")
    assert short_id("run-20260729", "run").startswith("RUN-")
    assert short_id("local-replan-1", "replan").startswith("RP-")
    assert raw not in display_ref(raw, "plan")


def test_semantic_labels_cover_dashboard_domains() -> None:
    assert display_strategy_name("global_game_balanced") == "博弈均衡全局调度方案"
    assert display_status("approved_with_warnings") == "已批准，保留风险提示"
    assert display_status("judge_resolved") == "裁决已完成"
    assert display_status("accepted") == "已接受"
    assert display_status("assigned") == "已分配"
    assert display_status("path_planned") == "路径已规划"
    assert display_status("need_review") == "需要复核"
    assert display_field_name("plan_id") == "调度方案编号"
    assert display_field_name("candidate_id") == "候选方案编号"
    assert display_field_name("runtime_collision_events") == "运行时真实碰撞事件"
    assert display_agent_name("TrafficSafetyAgent") == "交通安全智能体"
    assert display_agent_name("LLMOptimizationAdvisor") == "大模型优化顾问"
    assert display_event_name("battery_drop") == "电量异常下降"
    assert artifact_display("outputs/runs/r1/simulation/runtime_conflict_report.json") == "运行时冲突报告"


def test_display_projection_does_not_mutate_raw_payload() -> None:
    payload = {
        "run_id": "run-1",
        "plan_id": "global_game_balanced__opt_r1_b25b369c",
        "status": "approved_with_warnings",
    }
    before = deepcopy(payload)

    projected = {
        "运行": display_ref(payload["run_id"], "run"),
        "方案": display_ref(payload["plan_id"], "plan"),
        "状态": display_status(payload["status"]),
    }

    assert payload == before
    assert projected["运行"].startswith("RUN-")
    assert "P-" in projected["方案"]


def test_report_projection_hides_raw_ids_and_schema_tokens() -> None:
    manifest = {
        "run_id": "run-20260729",
        "initial_best_plan_id": "global_game_balanced",
        "judge_selected_candidate_id": "global_game_balanced",
        "adopted_optimized_plan_id": "global_game_balanced__opt_r1_abcd",
        "simulation_final_plan_id": "global_game_balanced__opt_r1_abcd",
        "report_plan_id": "global_game_balanced__opt_r1_abcd",
    }
    markdown = (
        "run_id=run-20260729; selected_plan_id=global_game_balanced; "
        "plan_id=global_game_balanced__opt_r1_abcd; status=approved"
    )

    projected = _project_report_markdown(markdown, manifest)

    assert "run_id" not in projected
    assert "selected_plan_id" not in projected
    assert "plan_id" not in projected
    assert "global_game_balanced" not in projected
    assert "RUN-" in projected
    assert "P-" in projected or "C-" in projected


def test_report_projection_uses_role_specific_refs_for_same_raw_id() -> None:
    raw = "global_game_balanced"
    manifest = {
        "initial_best_plan_id": raw,
        "judge_selected_candidate_id": raw,
    }
    markdown = f"初始方案：{raw}\n综合裁决候选：{raw}"

    projected = _project_report_markdown(markdown, manifest)

    assert f"初始方案：{display_ref(raw, 'plan')}" in projected
    assert f"综合裁决候选：{display_ref(raw, 'candidate')}" in projected


def test_prose_projection_covers_runtime_terms_and_unknown_global_plan() -> None:
    raw = (
        "LLMOptimizationAdvisor 建议提高 mrta.global_load_penalty，"
        "影响 global_nearest_greedy，状态 need_review。"
    )

    projected = project_display_text(raw)

    assert "LLMOptimizationAdvisor" not in projected
    assert "mrta.global_load_penalty" not in projected
    assert "global_nearest_greedy" not in projected
    assert "大模型优化顾问" in projected
    assert "全局负载惩罚系数" in projected
    assert "需要复核" in projected
    assert "P-" in projected


def test_risk_evidence_projection_hides_internal_object_ids_and_enums() -> None:
    raw = (
        "energy_risk:robot_005:task_order_031:low_battery; "
        "traffic_risk:wave_02:event_aisle_7:path_conflict"
    )

    projected = project_display_text(raw)

    for internal_token in (
        "energy_risk",
        "robot_005",
        "task_order_031",
        "low_battery",
        "traffic_risk",
        "wave_02",
        "event_aisle_7",
        "path_conflict",
    ):
        assert internal_token not in projected
    assert "能源风险" in projected
    assert "低电量" in projected
    assert "交通风险" in projected
    assert "路径冲突" in projected
    assert "R-" in projected
    assert "T-" in projected
    assert "W-" in projected
    assert "E-" in projected


def test_nested_assignment_path_is_counted_without_mutating_assignment() -> None:
    assignment = {
        "task_id": "task-1",
        "order_id": "order-1",
        "robot_id": "robot-1",
        "path": {"path": [{"x": 0, "y": 0}, {"x": 1, "y": 0}]},
        "status": "path_planned",
    }
    before = deepcopy(assignment)

    rows = _assignment_rows([assignment])

    assert assignment == before
    assert rows[0]["路径节点数"] == 2
    assert rows[0]["状态"] == "路径已规划"


def test_runtime_status_history_is_projected_without_mutation() -> None:
    history = [
        {
            "status": "OPTIMIZATION_RUNNING",
            "message": "OptimizationLoop is running.",
            "timestamp": "2026-07-29T00:00:00Z",
        }
    ]
    before = deepcopy(history)

    rows = _status_history_rows(history)

    assert history == before
    assert rows[0]["状态"] == "优化中"
    assert rows[0]["说明"] == "闭环优化正在运行。"
