"""Deterministic, auditable explanation for the final H-MARS plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hmars.core.output_paths import resolve_output_path
from hmars.rag.serialization import to_jsonable
from hmars.utils.time_utils import utc_now_str


def plan_name_cn(plan_id: str | None, strategy: str | None = None) -> str:
    value = str(plan_id or "")
    strategy_value = str(strategy or "")
    if "ortools_cp_sat" in value or "ortools_cp_sat" in strategy_value:
        base = "OR-Tools 优化调度"
    elif "auction_based" in value or "auction" in strategy_value:
        base = "拍卖式任务分配"
    elif "nearest_greedy" in value or "nearest_greedy" in strategy_value:
        base = "最近邻贪心调度"
    elif "game_balanced" in value or "game_balanced" in strategy_value:
        base = "博弈均衡调度"
    else:
        base = "多目标智能调度"
    prefixes = []
    if "fragile" in value:
        prefixes.append("易碎品优先")
    if "urgent" in value:
        prefixes.append("紧急订单优先")
    if "heavy" in value:
        prefixes.append("重货订单优先")
    return "、".join([*prefixes, base]) + "方案"


def build_final_plan_explanation(state: dict[str, Any]) -> dict[str, Any]:
    plan = state.get("best_plan", {}) if isinstance(state.get("best_plan"), dict) else {}
    metrics = plan.get("metrics", {}) if isinstance(plan.get("metrics"), dict) else {}
    trace = state.get("optimization_trace", {}) if isinstance(state.get("optimization_trace"), dict) else {}
    gate = state.get("plan_quality_gate", {}) if isinstance(state.get("plan_quality_gate"), dict) else {}
    judge = state.get("judge_decision", {}) if isinstance(state.get("judge_decision"), dict) else {}
    rounds = trace.get("rounds", []) if isinstance(trace.get("rounds"), list) else []
    adopted = [item for item in rounds if isinstance(item, dict) and item.get("adopted")]
    translated = [
        parameter
        for item in adopted
        for parameter in item.get("translated_parameters", [])
        if isinstance(parameter, dict)
    ]
    strategy = str(plan.get("strategy_name") or "unknown")
    plan_id = plan.get("plan_id")
    judge_requested_plan_id = judge.get("llm_selected_plan_id")
    judge_selected_plan_id = judge.get("selected_plan_id")
    judge_selection_reason = (
        judge.get("effective_selection_reason")
        or judge.get("selection_reason")
    )
    judge_llm_reason = judge.get("reason")
    final_plan_is_judge_candidate = bool(
        plan_id
        and judge_selected_plan_id
        and str(plan_id) == str(judge_selected_plan_id)
    )
    feasibility_guard_applied = bool(
        judge_requested_plan_id
        and judge_selected_plan_id
        and str(judge_requested_plan_id) != str(judge_selected_plan_id)
    )
    if judge_selection_reason:
        why_selected = str(judge_selection_reason)
        if not final_plan_is_judge_candidate and judge_selected_plan_id and plan_id:
            why_selected = (
                f"{why_selected} OptimizationLoop subsequently adopted {plan_id} "
                f"as a validated descendant of {judge_selected_plan_id}."
            )
    elif final_plan_is_judge_candidate or not judge_selected_plan_id:
        why_selected = str(
            judge_llm_reason
            or trace.get("stopped_reason")
            or "该方案在当前候选中具有更优的综合质量与风险表现。"
        )
    else:
        why_selected = str(
            trace.get("stopped_reason")
            or "最终方案由闭环优化与验证从 Judge 候选派生。"
        )
    wave_type = metrics.get("wave_type")
    constraints = []
    if metrics.get("rule_violation_count"):
        constraints.append("必须复核并消除剩余规则违规")
    if metrics.get("traffic_conflict_count"):
        constraints.append("交通冲突需经过 Traffic 与 MAPF 校验")
    if metrics.get("energy_low_battery_robot_count"):
        constraints.append("低电量机器人不得承担高风险长距离任务")
    constraints.append("任何 LLM 建议都不能绕过传统算法和硬约束")
    scenarios = ["多机器人共享通道和仓储资源的调度场景"]
    if wave_type == "fragile" or "fragile" in str(plan_id):
        scenarios.append("易碎品订单较多、需要兼顾安全和时效的波次")
    if wave_type == "urgent" or "urgent" in str(plan_id):
        scenarios.append("紧急订单和截止时间压力较高的波次")
    return {
        "run_id": state.get("run_id"),
        "generated_at_iso": utc_now_str(),
        "artifact_type": "final_plan_explanation",
        "artifact_role": "final_plan_explanation",
        "plan_id": plan_id,
        "judge_requested_plan_id": judge_requested_plan_id,
        "judge_selected_plan_id": judge_selected_plan_id,
        "final_optimized_plan_id": plan_id,
        "judge_llm_reason": judge_llm_reason,
        "judge_selection_reason": judge_selection_reason,
        "feasibility_guard_applied": feasibility_guard_applied,
        "final_plan_is_judge_candidate": final_plan_is_judge_candidate,
        "plan_name_cn": plan_name_cn(plan_id, strategy),
        "strategy": strategy,
        "why_selected": why_selected,
        "how_generated": (
            "系统先通过 WES 形成任务波次，再由 MRTA 生成候选分配，依次经过 MAPF、Traffic、Charging、"
            "RuleRAG 和 GameScoring 校验；质量不足时，多智能体与 LLMOptimizationAdvisor 的受限指令会"
            "转换为算法参数，重新生成并校验候选方案。"
        ),
        "optimization_rounds": trace.get("completed_optimization_rounds", max(0, len(rounds) - 1)),
        "optimization_applied": bool(adopted),
        "optimization_changes": translated,
        "execution_steps": [
            "按当前任务波次确定订单优先级与约束",
            f"使用 {strategy} 策略完成机器人任务分配",
            "使用 MAPF 生成无障碍时空路径",
            "执行交通冲突、充电资源和规则合规检查",
            "仿真中按路径执行任务，异常时触发受控重规划",
        ],
        "applicable_scenarios": scenarios,
        "key_constraints": constraints,
        "initial_score": (rounds[0].get("best_score") if rounds else metrics.get("game_total_score")),
        "final_score": metrics.get("game_total_score", plan.get("total_score")),
        "score_improvement": trace.get("score_improvement", 0.0),
        "quality_level": gate.get("quality_level", "unknown"),
        "accepted": bool(gate.get("accepted", False)),
        "manual_review_required": bool(gate.get("manual_review_required", False)),
        "algorithm_validation_chain": ["WES", "MRTA", "MAPF", "Traffic", "Charging", "RuleRAG", "GameScoring"],
        "usage_guidance": (
            "先确认质量门控、严重违规和交通冲突状态；通过门控后再用于正式调度。若仍为 poor/rejected，"
            "应把本次结果作为风险验证或人工复核依据。"
        ),
    }


def save_final_plan_explanation(explanation: dict[str, Any], output_dir: str = "outputs/schedules") -> str:
    target_dir = resolve_output_path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = utc_now_str().replace(":", "").replace("-", "").replace(".", "")
    path = target_dir / f"final_plan_explanation_{timestamp}.json"
    payload = {**explanation, "path": str(path)}
    path.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)
