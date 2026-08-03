"""Stable, professional display labels for internal H-MARS values.

This module is deliberately independent from Streamlit. It is a projection
layer only: callers pass raw identifiers/enums in and receive presentation
strings back. No raw object is modified and no persisted schema is changed.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import PurePath
import re
from typing import Any, Mapping


_KIND_PREFIXES = {
    "plan": "P",
    "candidate": "C",
    "run": "RUN",
    "replan": "RP",
    "task": "T",
    "order": "O",
    "robot": "R",
    "event": "E",
    "wave": "W",
}

_STRATEGY_LABELS = {
    "auction_based": "拍卖式任务分配方案",
    "nearest_greedy": "最近邻贪心调度方案",
    "ortools_cp_sat": "约束规划优化调度方案",
    "game_balanced": "博弈均衡调度方案",
    "energy_safe": "能源安全优先调度方案",
    "traffic_safe": "交通安全优先调度方案",
    "urgent_first": "紧急订单优先调度方案",
    "load_balanced": "负载均衡调度方案",
    "llm_guided": "大模型策略引导调度方案",
    "deadline_pressure": "截止期压力场景方案",
    "energy_pressure": "能源压力场景方案",
    "congestion_pressure": "拥堵压力场景方案",
    "mixed_risk": "混合风险场景方案",
    "balanced": "均衡场景方案",
}

_STATUS_LABELS = {
    "created": "已创建",
    "running": "运行中",
    "wes_done": "任务生成完成",
    "optimization_running": "优化中",
    "simulation_running": "仿真中",
    "completed": "已完成",
    "failed": "失败",
    "pending": "待处理",
    "busy": "执行任务",
    "moving": "移动中",
    "executing": "执行中",
    "idle": "空闲",
    "charging": "充电中",
    "fault": "故障",
    "blocked": "受阻",
    "skipped": "已跳过",
    "success": "成功",
    "feasible": "可行",
    "infeasible": "不可行",
    "optimal": "最优解",
    "acceptable": "可接受",
    "accepted": "已接受",
    "assigned": "已分配",
    "path_planned": "路径已规划",
    "need_review": "需要复核",
    "needs_review": "需要复核",
    "review_required": "需要复核",
    "warning": "风险提醒",
    "active": "生效中",
    "applied": "已应用",
    "not_applied": "未应用",
    "good": "良好",
    "excellent": "优秀",
    "poor": "较差",
    "manual_review": "需要人工复核",
    "approved": "已批准执行",
    "approved_with_warnings": "已批准，保留风险提示",
    "approve_with_conditions": "附条件批准",
    "rejected": "已拒绝",
    "judge_resolved": "裁决已完成",
    "awaiting_judge_round_3": "等待第三轮裁决",
    "direct_verified": "直接贡献已验证",
    "joint_verified": "联合贡献已验证",
    "proposed_not_adopted": "已提出但未采纳",
    "rejected_by_validator": "被参数校验器拒绝",
    "adopted_no_observed_gain": "已采纳但未观察到增益",
    "real_api": "真实大模型接口",
    "real_api_failed": "真实大模型调用失败",
    "mock_fallback": "失败后采用本地备用结果",
    "mock_local": "本地模拟模式",
    "fast_local": "快速模式本地分析",
    "not_called": "未调用",
    "fast_real": "快速真实模型模式",
    "full_real": "完整真实模型模式",
    "mock": "本地模拟模式",
    "support": "支持",
    "oppose": "反对",
    "suggest": "建议",
    "decide": "裁决",
    "report": "报告",
    "increase": "提高",
    "decrease": "降低",
    "set": "设定",
    "replace": "替换",
    "adjust": "调整",
    "real_agent_output": "智能体真实输出",
    "derived_from_agent_output": "由智能体输出归纳",
    "algorithm_fallback": "确定性算法备用分析",
    "all_directives_evaluated": "所有优化指令已完成校验",
}

_FIELD_LABELS = {
    "run_id": "运行编号",
    "dataset_id": "数据集编号",
    "config_hash": "配置指纹",
    "dataset_hash": "数据指纹",
    "plan_id": "调度方案编号",
    "plan_version": "调度方案版本",
    "candidate_id": "候选方案编号",
    "judge_selected_candidate_id": "综合裁决候选方案编号",
    "selected_plan_id": "裁决候选方案编号",
    "best_plan_id": "最优方案",
    "initial_plan_id": "初始方案",
    "initial_best_plan_id": "初始最优方案",
    "optimized_plan_id": "优化后方案",
    "adopted_optimized_plan_id": "采纳的优化方案",
    "final_plan_id": "最终方案",
    "final_executed_plan_id": "最终执行方案",
    "simulation_final_plan_id": "仿真最终方案",
    "report_plan_id": "报告绑定方案",
    "old_plan_id": "重规划前方案",
    "new_plan_id": "重规划后方案",
    "replan_id": "重规划版本编号",
    "robot_id": "机器人编号",
    "assigned_robot_id": "分配机器人",
    "task_id": "任务编号",
    "wave_id": "波次编号",
    "event_id": "事件编号",
    "event_type": "事件类型",
    "status": "状态",
    "phase": "任务阶段",
    "task_phase": "任务阶段",
    "battery": "剩余电量",
    "next_target": "下一目标",
    "blocked": "是否受阻",
    "replanned_task": "是否经重规划",
    "task_replanned": "是否经重规划",
    "trigger_time": "触发时刻",
    "time_step": "时间步",
    "affected_robot_ids": "受影响机器人",
    "affected_task_ids": "受影响任务",
    "affected_robots": "受影响机器人",
    "affected_tasks": "受影响任务",
    "reason": "原因",
    "description": "说明",
    "explanation": "解释",
    "success": "是否成功",
    "skipped": "是否跳过",
    "skipped_reason": "跳过原因",
    "execution_plan_applied": "是否应用到执行计划",
    "validation_feasible": "校验是否可行",
    "duration_seconds": "耗时（秒）",
    "start_time": "开始时刻",
    "finish_time": "完成时刻",
    "delay": "延迟",
    "completion_rate": "任务完成率",
    "runtime_collision_events": "运行时真实碰撞事件",
    "edge_swap_events": "边交换冲突事件",
    "runtime_narrow_aisle_capacity_events": "运行时窄巷容量违规事件",
    "narrow_aisle_capacity_samples": "窄巷容量违规采样数",
    "shared_resource_waits": "共享资源等待",
    "congestion_exposure_samples": "拥堵暴露样本",
    "proximity_warnings": "近距离告警",
    "duplicate_frame_samples_removed": "去重帧样本",
    "planning_quality": "规划质量",
    "execution_quality": "执行质量",
    "final_acceptance": "最终验收状态",
    "debate_status": "协商状态",
    "strategy_name": "调度策略",
    "candidate_ids": "涉及候选方案",
    "utility_change": "效用变化",
    "position": "立场",
    "confidence": "置信度",
    "argument": "论据",
    "evidence": "证据",
    "agent_name": "智能体",
    "from_agent": "发送方",
    "to_agent": "接收方",
    "round_id": "协商轮次",
    "state": "运行状态",
    "stage": "运行阶段",
    "stage_message": "阶段说明",
    "message": "说明",
    "timestamp": "时间戳",
    "created_at": "创建时间",
    "shelf_id": "货架编号",
    "product_id": "货品编号",
    "item_ids": "货品集合",
    "charger_id": "充电设施编号",
    "charging_rate": "充电速率",
    "occupied": "是否占用",
    "current_task_id": "当前任务",
    "assigned_task_id": "已分配任务",
    "order_id": "订单编号",
    "pickup": "取货位置",
    "delivery": "交付位置",
    "deadline": "截止时刻",
    "assigned_robot": "分配机器人",
    "task_sequence": "任务序列",
    "planned_start_time": "计划开始时刻",
    "planned_end_time": "计划结束时刻",
    "battery_curve": "电量变化曲线",
    "route": "规划路径",
    "raw_value": "原始指标值",
    "normalized_value": "归一化指标值",
    "weight": "权重",
    "weighted_score": "加权得分",
    "total_task_count": "任务总数",
    "completed_task_count": "完成任务数",
    "on_time_task_count": "按时完成任务数",
    "late_task_count": "逾期任务数",
    "total_lateness": "总延迟",
    "average_lateness": "平均延迟",
    "max_lateness": "最大延迟",
    "minimum_battery": "最低电量",
    "energy_failure_count": "能源执行失败数",
    "charging_action_count": "充电动作数",
    "unserved_charging_request_count": "未满足充电请求数",
    "assignment_changes": "任务分配变更数",
    "task_sequence_changed": "任务顺序是否变化",
    "charging_actions_changed": "充电动作是否变化",
    "accepted_directive_count": "采纳指令数",
    "accepted_parameters": "采纳参数",
    "plan_structurally_changed": "计划结构是否变化",
    "game_scoring.energy_safety_weight": "能源安全评分权重",
    "game_scoring.rule_compliance_weight": "规则合规评分权重",
    "mrta.global_load_penalty": "全局负载惩罚系数",
    "mrta.local_load_penalty": "局部负载惩罚系数",
    "mrta.low_battery_threshold": "任务分配低电量阈值",
    "mapf.max_time": "路径规划时域上限",
    "traffic.critical_conflict_threshold": "交通临界冲突阈值",
    "traffic.manual_review_severity_threshold": "交通人工复核严重度阈值",
    "charging.low_battery_threshold": "充电预警阈值",
    "charging.safe_battery_threshold": "充电安全阈值",
    "charging.reserve_battery": "任务执行保留电量",
    "energy_risk_score": "能源风险得分",
    "traffic_severity_score": "交通安全得分",
    "rule_compliance_score": "规则符合度",
    "best_score": "最优综合得分",
    "game_total_score": "统一口径综合得分",
}

_AGENT_LABELS = {
    "DispatcherAgent": "调度统筹智能体",
    "OrderPriorityAgent": "订单优先级智能体",
    "RobotResourceAgent": "机器人资源智能体",
    "TrafficSafetyAgent": "交通安全智能体",
    "ChargingResourceAgent": "充电资源智能体",
    "RuleRAGAgent": "规则检索智能体",
    "JudgeAgent": "综合裁决智能体",
    "ReportAgent": "报告生成智能体",
    "OptimizationAdvisor": "优化顾问",
    "LLMOptimizationAdvisor": "大模型优化顾问",
}

_EVENT_LABELS = {
    "robot_fault": "机器人故障",
    "aisle_blocked": "通道阻塞",
    "blocked_aisle": "通道阻塞",
    "urgent_order_inserted": "紧急订单插入",
    "charger_occupied": "充电设施占用",
    "battery_drop": "电量异常下降",
}

_ARTIFACT_LABELS = {
    "run_manifest": "运行证据清单",
    "final_acceptance": "最终验收判定",
    "runtime_conflict_report": "运行时冲突报告",
    "simulation_quality": "仿真质量报告",
    "planning_quality": "规划质量报告",
    "optimization_trace": "闭环优化轨迹",
    "agent_contribution_report": "智能体贡献报告",
    "a2a_messages": "多智能体协商消息",
    "a2a_opinions": "多智能体评价意见",
    "simulation_result": "动态仿真结果",
    "final_report": "最终运行报告",
    "dispatch_report": "调度分析报告",
}


def short_id(value: Any, kind: str = "plan", *, length: int = 8) -> str:
    """Return a deterministic short reference without exposing the raw ID."""

    if value is None or str(value).strip() in {"", "-"}:
        return "-"
    prefix = _KIND_PREFIXES.get(str(kind).lower(), str(kind).upper() or "ID")
    digest = sha256(str(value).encode("utf-8")).hexdigest()[: max(4, int(length))]
    return f"{prefix}-{digest}"


def display_strategy_name(
    value: Any,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Project an internal strategy/plan identifier to an academic Chinese name."""

    if metadata and metadata.get("display_name"):
        return str(metadata["display_name"])
    if value is None or str(value).strip() in {"", "-"}:
        return "未命名调度方案"
    lowered = str(value).lower()
    base = "候选调度方案"
    for key, label in _STRATEGY_LABELS.items():
        if key in lowered:
            base = label
            break
    if lowered.startswith("global_") and "全局" not in base:
        base = base.replace("调度方案", "全局调度方案")
    priorities: list[str] = []
    if "fragile" in lowered:
        priorities.append("易碎品优先")
    if "urgent" in lowered and "urgent_first" not in lowered:
        priorities.append("紧急订单优先")
    if "heavy" in lowered:
        priorities.append("重载任务优先")
    if priorities:
        base = "、".join([*priorities, base])
    round_match = re.search(r"(?:__|_)opt_r(\d+)", lowered)
    if round_match:
        base = f"{base}（第 {int(round_match.group(1))} 轮优化）"
    if "local_replan" in lowered or "runtime_replan" in lowered:
        base = f"{base}（运行时局部重规划）"
    elif "replan" in lowered:
        base = f"{base}（重规划版本）"
    return base


def display_status(value: Any) -> str:
    """Return a Chinese state label while accepting arbitrary enum instances."""

    if value is None or str(value).strip() in {"", "-"}:
        return "-"
    raw = getattr(value, "value", value)
    key = str(raw).strip().lower()
    return _STATUS_LABELS.get(key, str(raw))


def display_field_name(value: Any) -> str:
    """Return a Chinese heading for a raw schema field."""

    key = str(value or "").strip()
    return _FIELD_LABELS.get(key, key.replace("_", " "))


def display_agent_name(value: Any) -> str:
    """Return a professional Chinese role name for an agent class name."""

    raw = str(value or "").strip()
    return _AGENT_LABELS.get(raw, raw or "未知智能体")


def display_event_name(value: Any) -> str:
    """Return a Chinese name for a runtime event enum."""

    raw = getattr(value, "value", value)
    key = str(raw or "").strip().lower()
    return _EVENT_LABELS.get(key, str(raw or "未知事件"))


def artifact_display(value: Any) -> str:
    """Return a human-facing artifact name without changing its file path."""

    if value is None or str(value).strip() in {"", "-"}:
        return "当前运行缺失"
    name = PurePath(str(value).replace("\\", "/")).name
    stem = name.rsplit(".", 1)[0].lower()
    for key, label in _ARTIFACT_LABELS.items():
        if key in stem:
            return label
    return "运行证据文件"


def display_label(value: Any, category: str | None = None) -> str:
    """General label dispatcher used by tabular presentation code."""

    category_key = str(category or "").lower()
    if category_key in {"status", "quality", "mode", "source", "position"}:
        return display_status(value)
    if category_key == "field":
        return display_field_name(value)
    if category_key == "agent":
        return display_agent_name(value)
    if category_key == "event":
        return display_event_name(value)
    if category_key == "strategy":
        return display_strategy_name(value)
    if category_key == "artifact":
        return artifact_display(value)
    return str(value if value is not None else "-")


def display_ref(
    value: Any,
    kind: str = "plan",
    *,
    metadata: Mapping[str, Any] | None = None,
    include_name: bool | None = None,
) -> str:
    """Return a concise semantic reference such as a strategy plus short ID."""

    short = short_id(value, kind)
    if short == "-":
        return short
    kind_key = str(kind).lower()
    if include_name is None:
        include_name = kind_key in {"plan", "candidate"}
    if not include_name:
        return short
    if kind_key in {"plan", "candidate"}:
        return f"{display_strategy_name(value, metadata)}（{short}）"
    labels = {
        "run": "运行",
        "replan": "重规划",
        "task": "任务",
        "order": "订单",
        "robot": "机器人",
        "event": "事件",
        "wave": "波次",
    }
    return f"{labels.get(kind_key, '记录')} {short}"


def project_display_text(value: Any) -> str:
    """Project identifiers and implementation vocabulary inside prose.

    This is intended for default reader-facing reason/risk/argument text. The
    raw source remains available to callers for a collapsed technical view.
    """

    if value is None:
        return "-"
    text = str(value)
    sentence_labels = {
        "Run created.": "运行任务已创建。",
        "LangGraph workflow started.": "多智能体编排流程已启动。",
        "WES task waves generated.": "任务波次生成完成。",
        "OptimizationLoop is running.": "闭环优化正在运行。",
        "Digital-twin simulation is running.": "数字孪生仿真正在运行。",
        "Simulation-feedback candidate is being validated.": "正在校验仿真反馈候选方案。",
        "Full run completed.": "完整运行已完成。",
    }
    for raw, label in sentence_labels.items():
        text = text.replace(raw, label)
    text = re.sub(
        r"Full run failed:\s*([A-Za-z0-9_.-]+)\.",
        r"完整运行失败：\1。",
        text,
    )

    # Replace explicit schema/parameter tokens before matching generic IDs.
    token_labels: dict[str, str] = {
        key: label
        for key, label in _FIELD_LABELS.items()
        if "_" in key or "." in key
    }
    token_labels.update(_AGENT_LABELS)
    token_labels.update({
        key: label
        for key, label in _STATUS_LABELS.items()
        if "_" in key
    })
    token_labels.update({
        "OptimizationLoop": "闭环优化器",
        "HardConstraintValidator": "硬约束校验器",
        "ParameterValidator": "参数安全校验器",
        "GameScoring": "综合评分器",
        "RunEvidenceManifest": "运行证据清单",
        "FinalAcceptanceResolver": "最终验收解析器",
        "RuntimeConflictReport": "运行时冲突报告",
        "canonical score": "统一口径综合得分",
        "canonical_score": "统一口径综合得分",
        "agent_contribution_report": "智能体贡献报告",
        "runtime_conflict_report": "运行时冲突报告",
        "energy_risk": "能源风险",
        "traffic_risk": "交通风险",
        "deadline_risk": "截止期风险",
        "rule_violation": "规则违规",
        "low_battery": "低电量",
        "critical_battery": "临界低电量",
        "energy_failure": "能源执行失败",
        "unassigned_task": "未分配任务",
        "path_conflict": "路径冲突",
    })
    for raw, label in sorted(
        token_labels.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        text = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(raw)}(?![A-Za-z0-9_])",
            label,
            text,
        )

    patterns = (
        (r"(?<![A-Za-z0-9_])(replan_[A-Za-z0-9_-]+)", "replan"),
        (r"(?<![A-Za-z0-9_])(candidate_[A-Za-z0-9_-]+)", "candidate"),
        (r"(?<![A-Za-z0-9_])((?:global|plan)_[A-Za-z0-9_-]+)", "plan"),
        (r"(?<![A-Za-z0-9_])(robot[_-][A-Za-z0-9_-]+)", "robot"),
        (r"(?<![A-Za-z0-9_])(task[_-][A-Za-z0-9_-]+)", "task"),
        (r"(?<![A-Za-z0-9_])(order[_-][A-Za-z0-9_-]+)", "order"),
        (r"(?<![A-Za-z0-9_])(wave[_-][A-Za-z0-9_-]+)", "wave"),
        (r"(?<![A-Za-z0-9_])(event[_-][A-Za-z0-9_-]+)", "event"),
    )
    for pattern, kind in patterns:
        text = re.sub(
            pattern,
            lambda match: display_ref(match.group(1), kind),
            text,
        )
    return text
