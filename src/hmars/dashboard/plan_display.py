"""Human-friendly display helpers for schedule plan identifiers."""

from __future__ import annotations

from typing import Any


def display_plan_name(plan_id: str | None, metadata: dict[str, Any] | None = None) -> str:
    """Return a Chinese display name without changing the underlying plan_id."""

    if not plan_id:
        return "未知调度方案"
    text = str(plan_id)
    lowered = text.lower()
    base = "候选调度方案"
    if "auction_based" in lowered:
        base = "拍卖式任务分配方案"
    elif "nearest_greedy" in lowered:
        base = "最近邻贪心调度方案"
    elif "ortools_cp_sat" in lowered:
        base = "OR-Tools 优化调度方案"
    elif "game_balanced" in lowered:
        base = "博弈均衡调度方案"
    elif "energy_safe" in lowered:
        base = "电量安全优先调度方案"
    elif "traffic_safe" in lowered:
        base = "交通安全优先调度方案"
    elif "urgent_first" in lowered:
        base = "紧急订单优先调度方案"
    elif "load_balanced" in lowered:
        base = "负载均衡调度方案"
    elif "llm_guided" in lowered:
        base = "大模型建议引导的加权调度方案"

    prefixes: list[str] = []
    if "fragile" in lowered:
        prefixes.append("易碎品优先")
    if "urgent" in lowered:
        prefixes.append("紧急订单优先")
    if "heavy" in lowered:
        prefixes.append("重货订单优先")

    name = "、".join(prefixes + [base]) if prefixes else base
    if metadata and metadata.get("display_name"):
        return str(metadata["display_name"])
    return name


def plan_display_fields(plan_id: str | None, metadata: dict[str, Any] | None = None) -> dict[str, str]:
    """Return standard display fields used by dashboard pages."""

    return {
        "方案名称": display_plan_name(plan_id, metadata),
        "方案编号": str(plan_id or "-"),
    }


def format_plan_display(plan_id: str | None, metadata: dict[str, Any] | None = None) -> str:
    """Return a compact two-part plan label."""

    fields = plan_display_fields(plan_id, metadata)
    return f"{fields['方案名称']}（方案编号：{fields['方案编号']}）"
