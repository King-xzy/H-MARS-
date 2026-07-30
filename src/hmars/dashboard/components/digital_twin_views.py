"""Streamlit interaction helpers for warehouse and simulation digital twins."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.charts import make_simulation_animation_figure
from hmars.presentation.display_labels import (
    display_event_name,
    display_status,
    short_id,
)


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
    st.caption("动态图聚焦播放、事件与重规划；完整历史轨迹已移到按需复盘区。关键事件帧不会因抽样丢失。")
    control_col, speed_col = st.columns([1, 1])
    lightweight_mode = control_col.checkbox(
        "轻量模式（推荐）", value=True, key="simulation_lightweight_mode_v3",
        help="限制帧数、隐藏全量历史路径，并只突出当前焦点机器人。",
    )
    speed_label = speed_col.selectbox("播放速度", list(speed_options), index=1, key="simulation_playback_speed_v3")
    robot_ids = sorted({str(robot.get("robot_id")) for frame in frames for robot in frame.get("robots", []) if robot.get("robot_id")})
    focus_col, scope_col = st.columns([1, 1])
    focus = focus_col.selectbox("重点跟踪机器人", ["自动（活跃/事件机器人）", *robot_ids], key="simulation_focus_robot_v3")
    scope_labels = {
        "仅当前活跃机器人": "active",
        "当前事件相关机器人": "event",
        "用户选中的机器人": "selected",
        "全部机器人（高级）": "all",
    }
    scope_label = scope_col.selectbox("路径显示范围", list(scope_labels), index=0, key="simulation_path_scope_v3")
    options = simulation_layer_controls(lightweight_mode)
    options["selected_robot_id"] = None if focus.startswith("自动") else focus
    options["selected_robot_ids"] = [] if focus.startswith("自动") else [focus]
    options["path_scope"] = scope_labels[scope_label]
    options["show_all_paths"] = scope_labels[scope_label] == "all"
    options["lightweight_mode"] = lightweight_mode
    options["max_animation_frames"] = 120 if lightweight_mode else options.get("max_animation_frames", 300)
    figure_cache_key = _playback_cache_key(
        simulation, frames, options, speed_options[speed_label], warehouse_summary,
    )
    cached_figure = st.session_state.get("_hmars_simulation_playback_figure")
    cache_hit = isinstance(cached_figure, dict) and cached_figure.get("key") == figure_cache_key
    if cache_hit:
        figure = cached_figure["figure"]
        build_ms = 0.0
    else:
        started = perf_counter()
        figure = make_simulation_animation_figure(
            simulation, layer_options=options,
            frame_duration_ms=speed_options[speed_label], warehouse_summary=warehouse_summary,
            normalized_frames=frames,
        )
        build_ms = (perf_counter() - started) * 1000
        st.session_state["_hmars_simulation_playback_figure"] = {"key": figure_cache_key, "figure": figure}
    rendered_steps = [frame.name for frame in figure.frames] or [str(frames[0]["time_step"])]
    selected_time = st.select_slider("状态面板时间步", options=rendered_steps, value=rendered_steps[0], key="simulation_panel_time_v3")
    selected_frame = next((frame for frame in frames if str(frame["time_step"]) == str(selected_time)), frames[0])
    st.plotly_chart(
        figure, use_container_width=True, key="simulation_animation_chart_v3",
        config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )
    render_playback_performance(figure, build_ms, cache_hit)
    render_frame_panel(selected_frame)


def simulation_layer_controls(lightweight_mode: bool) -> dict[str, object]:
    with st.expander("仿真图层", expanded=False):
        mode = st.radio("标签", ["关键对象", "全部", "隐藏"], horizontal=True, key="simulation_label_mode_v3")
        max_frames = 120 if lightweight_mode else st.select_slider(
            "动画帧预算", options=[120, 180, 240, 300], value=240, key="simulation_frame_budget_v3",
            help="事件、重规划、任务完成和机器人状态变化帧始终保留。",
        )
        col1, col2, col3 = st.columns(3)
        return {
            "show_robots": col1.checkbox("机器人", True, key="sim3_robots"),
            "show_shelves": col1.checkbox("货架", True, key="sim3_shelves"),
            "show_obstacles": col1.checkbox("不可通行区", True, key="sim3_obstacles"),
            "show_workstations": col1.checkbox("工作站", True, key="sim3_workstations"),
            "show_delivery": col2.checkbox("交付点", True, key="sim3_delivery"),
            "show_chargers": col2.checkbox("充电桩", True, key="sim3_chargers"),
            "show_charging_zones": col2.checkbox("充电区", True, key="sim3_charging"),
            "show_congestion": col2.checkbox("拥堵热力", False, key="sim3_heat"),
            "show_history_paths": col3.checkbox("历史路径参考", False, key="sim3_history"),
            "show_current_path": col3.checkbox("当前路径", True, key="sim3_current"),
            "show_next_targets": col3.checkbox("当前任务目标", True, key="sim3_targets"),
            "show_events": col3.checkbox("事件/影响区", True, key="sim3_events"),
            "show_replans": col3.checkbox("重规划", True, key="sim3_replans"),
            "show_labels": mode != "隐藏", "show_all_labels": mode == "全部",
            "max_animation_frames": max_frames,
        }


def render_playback_performance(figure: Any, build_ms: float, cache_hit: bool) -> None:
    """Expose lightweight render diagnostics without crowding the playback."""
    metadata = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    with st.expander("播放性能统计", expanded=False):
        cols = st.columns(6)
        cols[0].metric("构图耗时", "缓存复用" if cache_hit else f"{build_ms:.0f} ms")
        cols[1].metric("源帧", metadata.get("source_frame_count", 0))
        cols[2].metric("播放帧", metadata.get("rendered_frame_count", len(figure.frames)))
        cols[3].metric("静态 trace", metadata.get("static_trace_count", len(figure.data)))
        cols[4].metric("路径机器人", metadata.get("selected_robot_count", 0))
        cols[5].metric("全量路径", "是" if metadata.get("show_all_paths") else "否")
        st.caption(
            f"帧级 trace 总数：{metadata.get('frame_trace_count', 0)}；"
            f"当前模式：{'轻量' if metadata.get('lightweight_mode') else '高级完整'}。"
        )


def _playback_cache_key(
    simulation: dict[str, Any], frames: list[dict[str, Any]], options: dict[str, Any],
    frame_duration_ms: int, warehouse_summary: dict[str, Any] | None,
) -> tuple[Any, ...]:
    first = frames[0] if frames else {}
    last = frames[-1] if frames else {}
    warehouse_map = (warehouse_summary or {}).get("warehouse_map", {}) if isinstance(warehouse_summary, dict) else {}
    return (
        simulation.get("simulation_id"), simulation.get("run_id"), len(frames),
        first.get("time_step"), last.get("time_step"), first.get("plan_id"), last.get("plan_id"),
        frame_duration_ms, tuple(sorted((key, repr(value)) for key, value in options.items())),
        len((warehouse_summary or {}).get("shelves", [])) if isinstance(warehouse_summary, dict) else 0,
        repr((warehouse_map.get("width"), warehouse_map.get("height"))) if isinstance(warehouse_map, dict) else "",
    )


def render_frame_panel(frame: dict[str, Any]) -> None:
    robots = frame.get("robots", [])
    active = [r for r in robots if str(r.get("status", "")).lower() in {"busy", "moving", "charging", "fault"} or r.get("task_id")]
    batteries = [(float(r.get("battery")), r.get("robot_id")) for r in robots if r.get("battery") is not None]
    lowest = min(batteries, default=(None, None))
    result = frame.get("active_replan_result") or {}
    event_names = [_event_label(event.get("event_type")) for event in frame.get("active_events", []) if isinstance(event, dict)]
    cols = st.columns(6)
    cols[0].metric("当前时间步", frame.get("time_step", "-"))
    cols[1].metric("当前方案", short_id(frame.get("plan_id"), "plan"))
    cols[2].metric("重规划版本", short_id(result.get("replan_id"), "replan"))
    cols[3].metric("完成 / 失败", f"{len(frame.get('completed_tasks', []))} / {len(frame.get('failed_tasks', []))}")
    cols[4].metric("活跃机器人", len(active))
    cols[5].metric("最低电量", f"{_short_robot(lowest[1])}: {lowest[0]}" if lowest[0] is not None else "-")
    st.warning("当前事件：" + "、".join(event_names)) if event_names else st.info("当前事件：无")
    applied = (result.get("metadata") or {}).get("execution_plan_applied", False) if isinstance(result, dict) else False
    if frame.get("replan_triggered"):
        if result.get("skipped"):
            st.warning(f"重规划已跳过：{result.get('skipped_reason') or result.get('explanation') or '未提供原因'}")
        elif result.get("success") and applied:
            st.success(
                "重规划已应用："
                f"{short_id(result.get('old_plan_id'), 'plan')} → "
                f"{short_id(result.get('new_plan_id'), 'plan')}"
            )
        elif result.get("success"):
            st.warning("已生成重规划建议，但执行引擎未切换 active plan。")
        else:
            st.error(f"重规划失败：{result.get('explanation') or result.get('reason') or '未知原因'}")
    if active:
        st.dataframe(pd.DataFrame([{
            "机器人": short_id(r.get("robot_id"), "robot"),
            "状态": display_status(r.get("status")),
            "当前任务": short_id(r.get("task_id"), "task"),
            "任务阶段": display_status(r.get("task_phase")),
            "剩余电量": r.get("battery"),
            "下一目标": _target_text(r.get("next_target")),
            "是否受阻": "是" if r.get("blocked", False) else "否",
            "是否经重规划": "是" if r.get("task_replanned", False) else "否",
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
            "重规划编号": short_id(result.get("replan_id"), "replan"),
            "触发原因": result.get("reason"),
            "原执行方案": short_id(result.get("old_plan_id"), "plan"),
            "新执行方案": short_id(result.get("new_plan_id"), "plan"),
            "是否成功": "是" if result.get("success") else "否",
            "是否跳过": "是" if result.get("skipped", False) else "否",
            "跳过原因": result.get("skipped_reason")
            or ("已达到重规划次数上限" if metadata.get("max_replans_reached") else None),
            "是否应用到执行计划": "是" if metadata.get("execution_plan_applied", False) else "否",
            "可行性校验": (
                "通过"
                if metadata.get("validation_feasible") is True
                else "未通过"
                if metadata.get("validation_feasible") is False
                else "-"
            ),
            "受影响机器人": [
                short_id(value, "robot")
                for value in metadata.get(
                    "affected_robot_ids",
                    result.get("affected_robots", []),
                )
            ],
            "受影响任务": [
                short_id(value, "task")
                for value in result.get("affected_tasks", [])
            ],
            "耗时（秒）": metadata.get("duration_seconds", metadata.get("replan_time")),
            "结果说明": result.get("explanation"),
        })
    return rows


def _short_robot(value: Any) -> str:
    text = str(value or "-"); digits = "".join(char for char in text if char.isdigit())
    return f"R{digits[-3:].zfill(3)}" if digits else text


def _target_text(value: Any) -> str:
    return f"({value.get('x', '-')}, {value.get('y', '-')})" if isinstance(value, dict) else "-"


def _event_label(value: Any) -> str:
    return display_event_name(value)
