"""Simulation result component."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.charts import make_replan_timeline_figure, make_robot_path_figure, make_simulation_animation_figure
from hmars.dashboard.components.status_cards import render_simulation_summary_cards
from hmars.dashboard.components.digital_twin_views import (
    render_simulation_playback,
    render_simulation_warnings,
    simulation_replan_rows,
)
from hmars.dashboard.data_adapters import extract_warehouse_summary, normalize_simulation_frames, parse_simulation_result
from hmars.dashboard.layout import render_warning_box
from hmars.dashboard.plan_display import plan_display_fields
from hmars.dashboard.session_state import (
    get_last_full_run_result,
    get_selected_evidence_run_id,
    set_selected_evidence_run_id,
)
from hmars.presentation.display_labels import (
    artifact_display,
    display_event_name,
    display_ref,
    display_status,
    short_id,
)


SPEED_OPTIONS = {"慢速：1000 ms": 1000, "标准：600 ms": 600, "快速：300 ms": 300}


def _load_simulation_artifact(client: HmarsApiClient, limit: int) -> tuple[dict[str, Any] | None, str]:
    result = get_last_full_run_result() or {}
    del limit
    run_id = get_selected_evidence_run_id() or (
        result.get("run_id") if isinstance(result, dict) else None
    )
    if not run_id:
        historical_run = st.text_input(
            "历史运行原始标识（用于精确追溯）",
            value="",
            key="simulation_historical_run_id",
        ).strip()
        if not historical_run:
            return None, "当前会话未选择运行；未读取其他运行的最新证据"
        run_id = historical_run
        set_selected_evidence_run_id(run_id)
    manifest = result.get("run_manifest") if isinstance(result, dict) else None
    if not isinstance(manifest, dict) or str(manifest.get("run_id")) != str(run_id):
        manifest_response = client.get_run_manifest(str(run_id))
        if not manifest_response.get("success"):
            return None, (
                f"当前运行 {short_id(run_id, 'run')} 的证据清单缺失："
                f"{manifest_response.get('error')}"
            )
        manifest = manifest_response.get("data", {})
    path = manifest.get("simulation_artifact") if isinstance(manifest, dict) else None
    if not path:
        return None, (
            f"当前运行 {short_id(run_id, 'run')} 缺少仿真结果；"
            "未使用其他运行的数据补齐"
        )
    content = _cached_run_simulation_artifact(client, str(run_id), str(path))
    source = (
        f"{display_ref(run_id, 'run')} · {artifact_display(path)}"
        if content.get("success")
        else f"{display_ref(run_id, 'run')} 的仿真证据读取失败：{content.get('error')}"
    )
    return (content if content.get("success") else None), source


def _cached_run_simulation_artifact(
    client: HmarsApiClient,
    run_id: str,
    artifact_path: str,
) -> dict[str, Any]:
    """Keep the large simulation artifact stable across Streamlit control reruns."""
    cache_key = f"_hmars_simulation_artifact::{run_id}::{artifact_path}"
    cached = st.session_state.get(cache_key)
    if isinstance(cached, dict):
        return cached
    content = client.get_run_artifact(run_id, artifact_path)
    if content.get("success"):
        for key in list(st.session_state):
            if str(key).startswith("_hmars_simulation_artifact::") and key != cache_key:
                del st.session_state[key]
        st.session_state[cache_key] = content
    return content


def render_simulation_view(client: HmarsApiClient, limit: int = 20) -> None:
    """Render latest simulation artifact and timeline."""

    page_started = perf_counter()
    st.markdown("本页用于复盘仿真执行过程，包括机器人逐时间步移动、异常事件、重规划触发、任务完成和完整轨迹。")
    with st.expander("按运行编号查看历史仿真", expanded=False):
        historical_run_id = st.text_input(
            "历史运行原始标识",
            value="",
            placeholder="必须明确输入；不会自动读取其他运行的最新证据",
            key="simulation_explicit_historical_run_id",
        )
        if st.button("读取该次运行的仿真证据", key="simulation_select_historical_run"):
            requested = historical_run_id.strip()
            if requested:
                set_selected_evidence_run_id(requested)
            else:
                st.warning("请输入明确的历史运行原始标识。")
    content_response, source = _load_simulation_artifact(client, limit)
    if not content_response:
        render_warning_box(f"无法读取仿真结果：{source}")
        return

    st.caption(f"数据来源：{source}")
    simulation = parse_simulation_result(content_response)
    warehouse_summary = _load_warehouse_summary(client)
    metrics = simulation.get("metrics", {})
    render_simulation_summary_cards(metrics)
    cols = st.columns(4)
    cols[0].metric("重规划触发数", len(simulation.get("replan_triggers", [])))
    cols[1].metric("重规划结果数", len(simulation.get("replan_results", [])))
    cols[2].metric("最低电量", metrics.get("min_battery", metrics.get("minimum_battery", "-")))
    cols[3].metric("总执行距离", metrics.get("total_execution_distance", metrics.get("total_path_distance", "-")))
    quality = simulation.get("quality_report", {}) if isinstance(simulation.get("quality_report"), dict) else {}
    quality_gate = simulation.get("quality_gate", {}) if isinstance(simulation.get("quality_gate"), dict) else {}
    runtime_conflicts = (
        simulation.get("runtime_conflict_report", {})
        if isinstance(simulation.get("runtime_conflict_report"), dict)
        else {}
    )
    if quality:
        st.subheader("仿真执行质量反馈")
        quality_cols = st.columns(4)
        quality_cols[0].metric("实际完成率", f"{float(quality.get('actual_completion', 0)):.1%}")
        quality_cols[1].metric("截止期延迟", quality.get("deadline_delay", 0))
        quality_cols[2].metric("能源执行失败", quality.get("energy_failure", 0))
        quality_cols[3].metric("重规划成功率", f"{float(quality.get('replan_success', 0)):.1%}")
        conflict_cols = st.columns(5)
        conflict_cols[0].metric(
            "真实顶点碰撞",
            runtime_conflicts.get(
                "runtime_collision_events",
                quality.get("runtime_collision_events", 0),
            ),
        )
        conflict_cols[1].metric(
            "边交换事件",
            runtime_conflicts.get("edge_swap_events", quality.get("edge_swap_events", 0)),
        )
        conflict_cols[2].metric(
            "共享资源等待",
            runtime_conflicts.get(
                "shared_resource_waits",
                quality.get("shared_resource_waits", 0),
            ),
        )
        conflict_cols[3].metric(
            "拥堵暴露样本",
            runtime_conflicts.get(
                "congestion_exposure_samples",
                quality.get("congestion_exposure_samples", 0),
            ),
        )
        conflict_cols[4].metric(
            "近距离告警",
            runtime_conflicts.get(
                "proximity_warnings",
                quality.get("proximity_warnings", 0),
            ),
        )
        legacy_samples = runtime_conflicts.get(
            "legacy_collision_sample_count",
            quality.get("legacy_collision_sample_count"),
        )
        if legacy_samples is not None:
            st.caption(
                "旧 collision_count 已废弃："
                f"{legacy_samples} 是逐帧共址样本；去重移除 "
                f"{runtime_conflicts.get('duplicate_frame_samples_removed', quality.get('duplicate_frame_samples_removed', 0))} "
                "个重复帧样本，不再展示为真实碰撞次数。"
            )
        if quality_gate.get("accepted"):
            st.success("仿真质量门控通过。")
        else:
            st.warning("仿真质量门控要求返回闭环优化器：" + "；".join(quality_gate.get("reasons", [])))
    render_simulation_warnings(simulation)

    frame_cache_key = f"_hmars_normalized_frames::{source}"
    normalized_frames = st.session_state.get(frame_cache_key)
    if not isinstance(normalized_frames, list):
        normalized_frames = normalize_simulation_frames(simulation)
        for key in list(st.session_state):
            if str(key).startswith("_hmars_normalized_frames::") and key != frame_cache_key:
                del st.session_state[key]
        st.session_state[frame_cache_key] = normalized_frames
    st.caption(f"数据读取与帧准备耗时：{(perf_counter() - page_started) * 1000:.0f} ms；后续图层切换复用当前仿真缓存。")
    render_simulation_playback(simulation, normalized_frames, warehouse_summary, SPEED_OPTIONS)

    with st.expander("静态完整轨迹复盘（按需加载）", expanded=False):
        st.caption("动态页默认不构建全量轨迹；需要整体路径复盘时再手动加载。")
        load_static_paths = st.checkbox("加载静态完整轨迹", value=False, key="simulation_load_static_paths_v3")
        if load_static_paths:
            robot_ids = sorted(
                {
                    str(robot.get("robot_id"))
                    for frame in simulation.get("frames", [])
                    for robot in frame.get("robot_states", [])
                    if isinstance(robot, dict) and robot.get("robot_id")
                }
            )
            show_all = st.checkbox("显示全部机器人轨迹", value=False, key="simulation_show_all_paths_v3")
            selected_ids = robot_ids if show_all else st.multiselect(
                "选择复盘机器人", robot_ids, default=robot_ids[:3], key="simulation_static_robot_selector_v3",
            )
            static_started = perf_counter()
            static_figure = make_robot_path_figure(simulation, warehouse_summary=warehouse_summary, selected_robot_ids=selected_ids)
            st.plotly_chart(static_figure, use_container_width=True, key="simulation_static_path_chart_v3")
            st.caption(
                f"静态轨迹构图耗时：{(perf_counter() - static_started) * 1000:.0f} ms；"
                f"机器人 {len(selected_ids)} 台；trace {len(static_figure.data)} 个。"
            )
    st.plotly_chart(make_replan_timeline_figure(simulation), use_container_width=True, key="simulation_replan_timeline_chart")

    st.subheader("任务完成表")
    st.dataframe(pd.DataFrame(_task_rows(simulation)), use_container_width=True)
    st.subheader("事件表")
    st.dataframe(pd.DataFrame(_event_rows(simulation)), use_container_width=True)
    st.subheader("重规划结果")
    st.dataframe(pd.DataFrame(simulation_replan_rows(simulation)), use_container_width=True)
    st.caption(f"Frame count: {len(simulation.get('frames', []))}")
    with st.expander("Simulation result JSON（按需加载）", expanded=False):
        st.caption("完整仿真 JSON 体积较大，默认不发送到浏览器。")
        if st.checkbox("加载完整 Simulation JSON", value=False, key="simulation_load_raw_json_v3"):
            st.json(simulation)


def _load_warehouse_summary(client: HmarsApiClient) -> dict[str, Any] | None:
    cached = st.session_state.get("_hmars_simulation_warehouse_summary")
    if isinstance(cached, dict):
        return cached
    response = client.warehouse_summary("data/sample")
    if not response["success"]:
        return None
    summary = extract_warehouse_summary(response)
    if summary:
        st.session_state["_hmars_simulation_warehouse_summary"] = summary
    return summary if summary else None


def _render_dynamic_playback(simulation: dict[str, Any], frames: list[dict[str, Any]], warehouse_summary: dict[str, Any] | None) -> None:
    st.subheader("动态仿真播放")
    st.caption("基于 simulation_result 中的 frames 数据，逐时间步展示机器人位置、电量状态、异常事件和重规划触发过程。")
    if not frames:
        st.warning("当前仿真结果未包含逐时间步 frames，无法播放动态仿真。")
        return
    if len(frames) > 300:
        st.info("当前 frames 较多，播放可能较慢；动态图默认展示前 300 帧。")

    speed_label = st.selectbox("播放速度", list(SPEED_OPTIONS), index=1)
    st.markdown(
        "图例说明：工作站是仓库作业处理区域，交付点是具体任务最终送达目标；"
        "充电区域用于补电等待与管控，充电桩是实际设备点位。"
    )
    layer_options = _layer_controls()
    time_steps = [frame["time_step"] for frame in frames]
    selected_time_step = st.select_slider("当前时间步", options=time_steps, value=time_steps[0])
    selected_frame = next((frame for frame in frames if frame["time_step"] == selected_time_step), frames[0])
    st.plotly_chart(
        make_simulation_animation_figure(
            simulation,
            layer_options=layer_options,
            frame_duration_ms=SPEED_OPTIONS[speed_label],
            warehouse_summary=warehouse_summary,
        ),
        use_container_width=True,
        key="simulation_animation_chart",
    )
    _render_current_frame_panel(selected_frame)


def _layer_controls() -> dict[str, bool]:
    with st.expander("图层开关", expanded=False):
        col1, col2, col3 = st.columns(3)
        return {
            "show_robots": col1.checkbox("显示机器人", value=True),
            "show_shelves": col1.checkbox("显示货架", value=True),
            "show_obstacles": col1.checkbox("显示障碍物", value=True),
            "show_chargers": col1.checkbox("显示充电桩", value=True),
            "show_workstations": col2.checkbox("显示工作站", value=True),
            "show_delivery": col2.checkbox("显示交付点", value=True),
            "show_charging_zones": col2.checkbox("显示充电区域", value=False),
            "show_congestion": col2.checkbox("显示拥堵区域", value=False),
            "show_narrow_aisles": col2.checkbox("显示窄通道", value=False),
            "show_history_paths": col3.checkbox("显示历史轨迹", value=False),
            "show_current_path": col3.checkbox("显示当前路径", value=True),
            "show_next_targets": col3.checkbox("显示下一步目标", value=True),
            "show_all_paths": col3.checkbox("显示全部路径", value=False),
            "show_events": col3.checkbox("显示异常事件", value=True),
            "show_replans": col3.checkbox("显示重规划标记", value=True),
            "show_all_labels": col3.checkbox("显示全部标签", value=False),
        }


def _render_current_frame_panel(frame: dict[str, Any]) -> None:
    robots = frame.get("robots", [])
    busy = [robot for robot in robots if str(robot.get("status", "")).lower() == "busy"]
    idle = [robot for robot in robots if str(robot.get("status", "")).lower() == "idle"]
    blocked = [robot for robot in robots if robot.get("blocked") or str(robot.get("status", "")).lower() == "fault"]
    cols = st.columns(5)
    cols[0].metric("当前时间步", frame.get("time_step"))
    cols[1].metric("机器人数量", len(robots))
    cols[2].metric("执行中机器人", len(busy))
    cols[3].metric("空闲机器人", len(idle))
    cols[4].metric("故障/阻塞机器人", len(blocked))
    cols2 = st.columns(4)
    cols2[0].metric("当前完成任务数", len(frame.get("completed_tasks", [])))
    cols2[1].metric("当前失败任务数", len(frame.get("failed_tasks", [])))
    plan_fields = plan_display_fields(frame.get("plan_id"))
    cols2[2].metric("方案名称", plan_fields["方案名称"])
    cols2[3].metric("当前整体完成率", f"{float(frame.get('completion_rate', 0)):.1%}")
    st.caption(f"调度方案编号：{plan_fields['调度方案编号']}")
    st.info(frame.get("narrative", "当前时间步暂无执行说明。"))

    active_rows = []
    for robot in robots:
        if not robot.get("task_id") and str(robot.get("status", "")).lower() == "idle":
            continue
        active_rows.append(
            {
                "机器人": _short_robot_id(robot.get("robot_id")),
                "机器人编号": short_id(robot.get("robot_id"), "robot"),
                "状态": _robot_status_label(robot.get("status")),
                "任务阶段": _task_phase_label(robot.get("task_phase")),
                "当前任务": short_id(robot.get("task_id"), "task"),
                "下一目标": _target_text(robot.get("next_target")),
                "电量": robot.get("battery"),
                "是否重规划接管": robot.get("task_replanned", False),
            }
        )
    if active_rows:
        st.markdown("**当前活动机器人**")
        st.dataframe(pd.DataFrame(active_rows), use_container_width=True, hide_index=True)
    if frame.get("newly_completed_tasks"):
        st.success("本时间步新增完成任务：" + "、".join(frame["newly_completed_tasks"]))
    if frame.get("newly_failed_tasks"):
        st.error("本时间步新增失败任务：" + "、".join(frame["newly_failed_tasks"]))

    events = frame.get("active_events", [])
    if events:
        st.warning("当前异常事件：" + "；".join(_event_type_label(event.get("event_type")) for event in events if isinstance(event, dict)))
        st.dataframe(pd.DataFrame(_current_event_rows(events)), use_container_width=True)
    else:
        st.info("当前时间步没有异常事件。")

    if frame.get("replan_triggered"):
        st.warning("本时间步触发重规划。系统根据异常事件和当前执行状态尝试生成新的调度方案。")
        result = frame.get("active_replan_result") or {}
        st.json(
            {
                "trigger": frame.get("active_replan_trigger"),
                "原执行方案": display_ref(result.get("old_plan_id"), "plan"),
                "新执行方案": display_ref(result.get("new_plan_id"), "plan"),
                "执行结果": "成功" if result.get("success") else "失败",
                "结果说明": result.get("explanation"),
            }
        )
        if result.get("old_plan_id") and result.get("old_plan_id") == result.get("new_plan_id"):
            st.info("当前重规划未生成新的方案编号，说明本轮重规划可能只是调整执行状态或沿用原方案，后续可进一步优化重规划版本管理。")
        metadata = result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}
        if result.get("success") and not metadata.get("execution_plan_applied", False):
            st.info("重规划已生成建议方案，但当前仿真执行引擎尚未切换到该方案；页面不会将建议方案伪装成已执行方案。")
    else:
        st.info("当前时间步未触发重规划。")
    if frame.get("notes"):
        with st.expander("当前时间步执行日志", expanded=False):
            for note in frame.get("notes", []):
                st.write(f"- {note}")


def _event_rows(simulation: dict[str, Any]) -> list[dict[str, Any]]:
    triggers = simulation.get("replan_triggers", [])
    results = simulation.get("replan_results", [])
    trigger_event_ids = {trigger.get("event_id") for trigger in triggers if isinstance(trigger, dict)}
    result_reasons = {result.get("reason") for result in results if isinstance(result, dict)}
    rows = []
    for event in simulation.get("injected_events", []):
        event_id = event.get("event_id")
        matching_triggers = [trigger for trigger in triggers if trigger.get("event_id") == event_id]
        rows.append(
            {
                "事件编号": short_id(event_id, "event"),
                "触发时刻": event.get("trigger_time"),
                "事件类型": _event_type_label(event.get("event_type")),
                "受影响机器人": [
                    short_id(value, "robot")
                    for value in event.get("affected_robot_ids", [])
                ],
                "受影响任务": [
                    short_id(value, "task")
                    for value in event.get("affected_task_ids", [])
                ],
                "事件说明": event.get("description"),
                "是否触发重规划": event_id in trigger_event_ids,
                "是否生成重规划结果": any(trigger.get("reason") in result_reasons for trigger in matching_triggers),
            }
        )
    return rows


def _replan_rows(simulation: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for result in simulation.get("replan_results", []):
        rows.append(
            {
                "重规划编号": short_id(result.get("replan_id"), "replan"),
                "触发原因": result.get("reason"),
                "原执行方案": short_id(result.get("old_plan_id"), "plan"),
                "新执行方案": short_id(result.get("new_plan_id"), "plan"),
                "是否成功": "是" if result.get("success") else "否",
                "是否跳过": "是" if result.get("skipped", False) else "否",
                "跳过原因": result.get("skipped_reason"),
                "是否应用到执行计划": (
                    "是"
                    if (result.get("metadata") or {}).get("execution_plan_applied", False)
                    else "否"
                ),
                "可行性校验": (
                    "通过"
                    if (result.get("metadata") or {}).get("validation_feasible") is True
                    else "未通过"
                    if (result.get("metadata") or {}).get("validation_feasible") is False
                    else "-"
                ),
                "结果说明": result.get("explanation"),
                "受影响任务": [
                    short_id(value, "task")
                    for value in result.get("affected_tasks", [])
                ],
            }
        )
    return rows


def _task_rows(simulation: dict[str, Any]) -> list[dict[str, Any]]:
    frames = simulation.get("frames", [])
    last = frames[-1] if frames else {}
    rows = []
    for task in last.get("task_states", []) if isinstance(last, dict) else []:
        rows.append(
            {
                "任务编号": short_id(task.get("task_id"), "task"),
                "分配机器人": short_id(task.get("assigned_robot_id"), "robot"),
                "开始时刻": task.get("start_time"),
                "完成时刻": task.get("finish_time"),
                "状态": display_status(task.get("status")),
                "任务阶段": _task_phase_label(task.get("phase")),
                "取货位置": _target_text(task.get("pickup_location")),
                "交付位置": _target_text(task.get("delivery_location")),
                "是否经过重规划": task.get("replanned", False),
                "延迟": task.get("delay", 0),
            }
        )
    return rows


def _short_robot_id(value: Any) -> str:
    text = str(value or "robot")
    digits = "".join(char for char in text if char.isdigit())
    return f"R{digits[-3:].zfill(3)}" if digits else text


def _target_text(value: Any) -> str:
    if not isinstance(value, dict):
        return "-"
    return f"({value.get('x', '-')}, {value.get('y', '-')})"


def _task_phase_label(value: Any) -> str:
    return {
        "pending": "待执行",
        "to_pickup": "前往取货",
        "to_delivery": "配送中",
        "waiting": "等待",
        "charging": "充电中",
        "fault": "故障",
        "completed": "已完成",
        "failed": "失败",
    }.get(str(value), str(value or "未知"))


def _robot_status_label(value: Any) -> str:
    return {
        "busy": "执行任务",
        "idle": "空闲",
        "charging": "充电中",
        "fault": "故障",
    }.get(str(value).lower(), str(value or "未知"))


def _render_simulation_warnings(simulation: dict[str, Any]) -> None:
    triggers = simulation.get("replan_triggers", [])
    results = simulation.get("replan_results", [])
    if len(triggers) > len(results):
        st.warning("有事件触发了重规划信号，但未生成重规划结果，请检查跳过原因或重规划次数上限。")
    if any(item.get("skipped") for item in results):
        st.warning("存在被跳过的重规划结果，请查看跳过原因。")
    if any(item.get("old_plan_id") == item.get("new_plan_id") for item in results):
        st.warning("当前重规划沿用了原方案，未形成新的版本化执行方案。")
    charger_events = [item for item in simulation.get("injected_events", []) if str(item.get("event_type", "")).endswith("charger_occupied")]
    if charger_events and not any("charger_occupied" in str(item.get("reason", "")) and item.get("success") for item in results):
        st.info("充电设施占用事件没有生成成功重规划结果，请查看跳过原因或重规划次数上限。")
    urgent_events = [item for item in simulation.get("injected_events", []) if str(item.get("event_type", "")).endswith("urgent_order_inserted")]
    task_ids = {
        task.get("task_id")
        for frame in simulation.get("frames", [])
        for task in frame.get("task_states", [])
        if isinstance(frame, dict) and isinstance(task, dict)
    }
    if urgent_events and not any(str(task_id).startswith("order_emergency") or str(task_id).startswith("urgent") for task_id in task_ids):
        st.info("紧急插单事件尚未形成可执行任务。")
    metrics = simulation.get("metrics", {})
    min_battery = metrics.get("min_battery", metrics.get("minimum_battery"))
    if min_battery is not None and float(min_battery) < 20:
        st.error(f"最低电量低于阈值：{min_battery}")


def _current_event_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "事件编号": short_id(event.get("event_id"), "event"),
            "事件类型": _event_type_label(event.get("event_type")),
            "触发时刻": event.get("trigger_time"),
            "受影响机器人": [
                short_id(value, "robot")
                for value in event.get("affected_robot_ids", [])
            ],
            "受影响任务": [
                short_id(value, "task")
                for value in event.get("affected_task_ids", [])
            ],
            "事件说明": event.get("description"),
        }
        for event in events
        if isinstance(event, dict)
    ]


def _event_type_label(event_type: object) -> str:
    return display_event_name(event_type)
