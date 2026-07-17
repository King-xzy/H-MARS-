"""Streamlit interaction helpers for warehouse and simulation digital twins."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.charts import make_simulation_animation_figure


def warehouse_layer_controls() -> dict[str, object]:
    """Return semantic warehouse layer settings with explicit label modes."""
    with st.expander("地图图层与标签", expanded=True):
        label_mode = st.radio(
            "标签模式", ["简洁模式", "显示全部标签", "隐藏标签"], horizontal=True,
            help="简洁模式仅显示机器人 ID；其余对象详情通过悬停查看。",
        )
        col1, col2, col3 = st.columns(3)
        return {
            "show_robots": col1.checkbox("机器人", True, key="wh_layer_robots"),
            "show_shelves": col1.checkbox("货架块", True, key="wh_layer_shelves"),
            "show_obstacles": col1.checkbox("不可通行区", True, key="wh_layer_obstacles"),
            "show_workstations": col1.checkbox("工作站", True, key="wh_layer_workstations"),
            "show_delivery": col2.checkbox("交付点", True, key="wh_layer_delivery"),
            "show_chargers": col2.checkbox("充电桩", True, key="wh_layer_chargers"),
            "show_charging_zones": col2.checkbox("充电区", True, key="wh_layer_charging_zones"),
            "show_congestion": col2.checkbox("拥堵热力图", False, key="wh_layer_heat"),
            "show_narrow_aisles": col3.checkbox("窄通道", False, key="wh_layer_narrow"),
            "show_tasks": col3.checkbox("任务目标", False, key="wh_layer_tasks"),
            "show_paths": col3.checkbox("路径（有数据时）", False, key="wh_layer_paths"),
            "show_labels": label_mode != "隐藏标签",
            "show_all_labels": label_mode == "显示全部标签",
        }


def render_simulation_playback(
    simulation: dict[str, Any], frames: list[dict[str, Any]], warehouse_summary: dict[str, Any] | None,
    speed_options: dict[str, int],
) -> None:
    """Render playback, layer controls, robot focus, and frame explanation."""
    st.subheader("动态数字孪生回放")
    if not frames:
        st.warning("当前仿真结果不包含逐时间步 frames，无法播放。")
        return
    st.caption("图内时间滑块控制动画；下方时间步选择器同步更新状态摘要。抽样不会丢失关键事件帧。")
    speed_label = st.selectbox("播放速度", list(speed_options), index=1, key="simulation_playback_speed_v2")
    robot_ids = sorted({str(robot.get("robot_id")) for frame in frames for robot in frame.get("robots", []) if robot.get("robot_id")})
    focus = st.selectbox("重点跟踪机器人", ["自动（活跃/事件机器人）", *robot_ids], key="simulation_focus_robot")
    options = simulation_layer_controls()
    options["selected_robot_id"] = None if focus.startswith("自动") else focus
    time_steps = [frame["time_step"] for frame in frames]
    selected_time = st.select_slider("状态面板时间步", options=time_steps, value=time_steps[0], key="simulation_panel_time_v2")
    selected_frame = next((frame for frame in frames if frame["time_step"] == selected_time), frames[0])
    st.plotly_chart(
        make_simulation_animation_figure(
            simulation, layer_options=options,
            frame_duration_ms=speed_options[speed_label], warehouse_summary=warehouse_summary,
        ), use_container_width=True, key="simulation_animation_chart_v2",
        config={"scrollZoom": True, "displaylogo": False},
    )
    render_frame_panel(selected_frame)


def simulation_layer_controls() -> dict[str, object]:
    with st.expander("仿真图层", expanded=False):
        mode = st.radio("标签", ["关键对象", "全部", "隐藏"], horizontal=True, key="simulation_label_mode_v2")
        col1, col2, col3 = st.columns(3)
        return {
            "show_robots": col1.checkbox("机器人", True, key="sim2_robots"),
            "show_shelves": col1.checkbox("货架", True, key="sim2_shelves"),
            "show_obstacles": col1.checkbox("不可通行区", True, key="sim2_obstacles"),
            "show_workstations": col1.checkbox("工作站", True, key="sim2_workstations"),
            "show_delivery": col2.checkbox("交付点", True, key="sim2_delivery"),
            "show_chargers": col2.checkbox("充电桩", True, key="sim2_chargers"),
            "show_charging_zones": col2.checkbox("充电区", True, key="sim2_charging"),
            "show_congestion": col2.checkbox("拥堵热力", False, key="sim2_heat"),
            "show_history_paths": col3.checkbox("历史路径", True, key="sim2_history"),
            "show_current_path": col3.checkbox("当前路径", True, key="sim2_current"),
            "show_next_targets": col3.checkbox("任务目标", True, key="sim2_targets"),
            "show_events": col3.checkbox("事件/影响区", True, key="sim2_events"),
            "show_replans": col3.checkbox("重规划", True, key="sim2_replans"),
            "show_labels": mode != "隐藏", "show_all_labels": mode == "全部",
        }


def render_frame_panel(frame: dict[str, Any]) -> None:
    robots = frame.get("robots", [])
    active = [r for r in robots if str(r.get("status", "")).lower() in {"busy", "moving", "charging", "fault"} or r.get("task_id")]
    batteries = [(float(r.get("battery")), r.get("robot_id")) for r in robots if r.get("battery") is not None]
    lowest = min(batteries, default=(None, None))
    result = frame.get("active_replan_result") or {}
    event_names = [_event_label(event.get("event_type")) for event in frame.get("active_events", []) if isinstance(event, dict)]
    cols = st.columns(6)
    cols[0].metric("当前时间步", frame.get("time_step", "-"))
    cols[1].metric("plan_id", str(frame.get("plan_id") or "-")[:18])
    cols[2].metric("replan_id", str(result.get("replan_id") or "-")[:18])
    cols[3].metric("完成 / 失败", f"{len(frame.get('completed_tasks', []))} / {len(frame.get('failed_tasks', []))}")
    cols[4].metric("活跃机器人", len(active))
    cols[5].metric("最低电量", f"{_short_robot(lowest[1])}: {lowest[0]}" if lowest[0] is not None else "-")
    st.warning("当前事件：" + "、".join(event_names)) if event_names else st.info("当前事件：无")
    applied = (result.get("metadata") or {}).get("execution_plan_applied", False) if isinstance(result, dict) else False
    if frame.get("replan_triggered"):
        if result.get("skipped"):
            st.warning(f"重规划已跳过：{result.get('skipped_reason') or result.get('explanation') or '未提供原因'}")
        elif result.get("success") and applied:
            st.success(f"重规划已应用：{result.get('old_plan_id')} → {result.get('new_plan_id')}")
        elif result.get("success"):
            st.warning("已生成重规划建议，但执行引擎未切换 active plan。")
        else:
            st.error(f"重规划失败：{result.get('explanation') or result.get('reason') or '未知原因'}")
    if active:
        st.dataframe(pd.DataFrame([{
            "robot_id": r.get("robot_id"), "status": r.get("status"), "task_id": r.get("task_id"),
            "phase": r.get("task_phase"), "battery": r.get("battery"),
            "next_target": _target_text(r.get("next_target")), "blocked": r.get("blocked", False),
            "replanned_task": r.get("task_replanned", False),
        } for r in active]), use_container_width=True, hide_index=True)


def render_simulation_warnings(simulation: dict[str, Any]) -> None:
    """Expose execution failures and skipped replans with actionable wording."""
    metrics = simulation.get("metrics", {}) if isinstance(simulation.get("metrics"), dict) else {}
    results = simulation.get("replan_results", [])
    failed = simulation.get("failed_tasks", [])
    min_battery = metrics.get("min_battery", metrics.get("minimum_battery"))
    try:
        battery = float(min_battery) if min_battery is not None else None
    except (TypeError, ValueError):
        battery = None
    if battery is not None and battery < 0:
        st.error(f"执行层能源失败：最低电量 {battery:.2f} < 0。方案在仿真中不可持续，不能视为可执行调度结果。")
    elif battery is not None and battery < 20:
        st.warning(f"低电量风险：最低电量 {battery:.2f}，已进入安全阈值。")
    if failed:
        st.error(f"未完成/失败任务 {len(failed)} 个：{', '.join(map(str, failed[:8]))}{'…' if len(failed) > 8 else ''}")
    skipped = [item for item in results if isinstance(item, dict) and item.get("skipped")]
    if skipped:
        counts: dict[str, int] = {}
        for item in skipped:
            reason = str(item.get("skipped_reason") or "未提供原因"); counts[reason] = counts.get(reason, 0) + 1
        st.warning("跳过的重规划：" + "；".join(f"{reason} ×{count}" for reason, count in counts.items()))
    triggers = simulation.get("replan_triggers", [])
    if len(triggers) > len(results):
        st.warning(f"{len(triggers)-len(results)} 个重规划触发没有对应结果，常见原因是 max_replans 上限或事件影响为空。")
    urgent = [e for e in simulation.get("injected_events", []) if "urgent" in str(e.get("event_type", "")).lower()]
    task_ids = {str(task.get("task_id")) for frame in simulation.get("frames", []) if isinstance(frame, dict) for task in frame.get("task_states", []) if isinstance(task, dict)}
    if urgent and not any(task_id.startswith(("order_emergency", "urgent")) for task_id in task_ids):
        st.warning("紧急订单事件未形成可执行任务；请检查 affected_task_ids 与事件处理说明。")


def simulation_replan_rows(simulation: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for result in simulation.get("replan_results", []):
        metadata = result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}
        rows.append({
            "replan_id": result.get("replan_id"), "reason": result.get("reason"),
            "old_plan_id": result.get("old_plan_id"), "new_plan_id": result.get("new_plan_id"),
            "success": result.get("success"), "skipped": result.get("skipped", False),
            "skipped_reason": result.get("skipped_reason") or ("max_replans reached" if metadata.get("max_replans_reached") else None),
            "execution_plan_applied": metadata.get("execution_plan_applied", False),
            "validation_feasible": metadata.get("validation_feasible"),
            "affected_robots": metadata.get("affected_robot_ids", result.get("affected_robots", [])),
            "affected_tasks": result.get("affected_tasks", []),
            "duration_seconds": metadata.get("duration_seconds", metadata.get("replan_time")),
            "explanation": result.get("explanation"),
        })
    return rows


def _short_robot(value: Any) -> str:
    text = str(value or "-"); digits = "".join(char for char in text if char.isdigit())
    return f"R{digits[-3:].zfill(3)}" if digits else text


def _target_text(value: Any) -> str:
    return f"({value.get('x', '-')}, {value.get('y', '-')})" if isinstance(value, dict) else "-"


def _event_label(value: Any) -> str:
    return {"robot_fault": "机器人故障", "aisle_blocked": "通道阻塞", "blocked_aisle": "通道阻塞", "urgent_order_inserted": "紧急插单", "charger_occupied": "充电桩占用", "battery_drop": "电量异常下降"}.get(str(value).lower(), str(value or "事件"))
