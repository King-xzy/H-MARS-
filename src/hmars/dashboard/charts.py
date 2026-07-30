"""Layered Plotly visualizations for the H-MARS dashboard."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import plotly.graph_objects as go

from hmars.dashboard.data_adapters import normalize_simulation_frames
from hmars.presentation.display_labels import (
    display_event_name,
    display_field_name,
    display_ref,
    display_status,
    short_id,
)


DEFAULT_LAYER_OPTIONS: dict[str, Any] = {
    "show_robots": True, "show_shelves": True, "show_obstacles": True,
    "show_chargers": True, "show_workstations": True, "show_delivery": True,
    "show_charging_zones": True, "show_congestion": False,
    "show_narrow_aisles": False, "show_tasks": False, "show_paths": False,
    "show_history_paths": False, "show_current_path": True,
    "show_next_targets": True, "show_all_paths": False,
    "show_events": True, "show_replans": True, "show_labels": True,
    "show_all_labels": False, "selected_robot_id": None,
    "selected_robot_ids": [], "path_scope": "active",
    "lightweight_mode": True, "max_animation_frames": 120,
}


def make_warehouse_map_figure(summary: dict[str, Any], layer_options: dict[str, Any] | None = None) -> go.Figure:
    """Render a warehouse overview as semantic layers rather than a debug scatter."""
    options = _options(layer_options)
    fig = go.Figure()
    if not _warehouse_map(summary):
        fig.add_annotation(text="当前数据不包含可绘制的仓库地图。", x=.5, y=.5, showarrow=False)
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        return fig
    viewport = _warehouse_viewport(summary)
    _add_warehouse_layers(fig, summary, options, viewport)
    if options["show_tasks"]:
        _add_task_targets(fig, summary.get("orders", []), options["show_all_labels"])
    _style_map(fig, "H-MARS 仓库数字孪生总览", viewport)
    fig.add_annotation(
        text="固定设施的轻微错位仅用于避免视觉重叠；悬停信息显示真实逻辑坐标。",
        xref="paper", yref="paper", x=0, y=-.12, showarrow=False,
        font={"size": 11, "color": "#64748b"},
    )
    return fig


def make_simulation_animation_figure(
    simulation: dict[str, Any], layer_options: dict[str, Any] | None = None,
    frame_duration_ms: int = 600, warehouse_summary: dict[str, Any] | None = None,
    normalized_frames: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Render an event-preserving digital-twin playback."""
    options = _options(layer_options)
    all_frames = normalized_frames if normalized_frames is not None else normalize_simulation_frames(simulation)
    fig = go.Figure()
    if not all_frames:
        fig.add_annotation(text="当前仿真结果没有逐时间步帧数据。", x=.5, y=.5, showarrow=False)
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        return fig
    maximum = max(20, _positive_int(options.get("max_animation_frames"), 120))
    frames = _sample_frames(all_frames, maximum)
    viewport = _warehouse_viewport(warehouse_summary) if warehouse_summary else _frames_viewport(frames)
    if warehouse_summary:
        _add_warehouse_layers(fig, warehouse_summary, options, viewport, include_robots=False)
        if options.get("lightweight_mode", True):
            for trace in fig.data:
                trace.showlegend = False
    start = len(fig.data)
    dynamic = _dynamic_traces(frames[0], options, frames[:1])
    fig.add_traces(dynamic)
    indices = list(range(start, start + len(dynamic)))
    fig.frames = [
        go.Frame(
            name=str(frame["time_step"]),
            data=_dynamic_traces(frame, options, frames[:index + 1]),
            traces=indices,
                 layout=go.Layout(title={"text": _simulation_title(frame)}))
        for index, frame in enumerate(frames)
    ]
    steps = [{
        "args": [[str(frame["time_step"])], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
        "label": str(frame["time_step"]), "method": "animate",
    } for frame in frames]
    _style_map(fig, _simulation_title(frames[0]), viewport)
    fig.update_layout(
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0, "y": -.11, "buttons": [
            _play_button("播放", frame_duration_ms),
            _play_button("快进 3×", max(60, frame_duration_ms // 3)),
            {"label": "暂停", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
        ]}],
        sliders=[{"active": 0, "currentvalue": {"prefix": "时间步："}, "pad": {"t": 52}, "steps": steps}],
        meta={
            "source_frame_count": len(all_frames),
            "rendered_frame_count": len(frames),
            "static_trace_count": len(fig.data),
            "dynamic_trace_count": len(dynamic),
            "frame_trace_count": len(frames) * len(dynamic),
            "selected_robot_count": len(_path_robot_ids(frames[0], options)),
            "show_all_paths": options.get("path_scope") == "all" or bool(options.get("show_all_paths")),
            "lightweight_mode": bool(options.get("lightweight_mode")),
        },
    )
    if len(frames) < len(all_frames):
        fig.add_annotation(
            text=f"抽样显示 {len(frames)}/{len(all_frames)} 帧；事件、重规划和状态变化帧已保留。",
            xref="paper", yref="paper", x=1, y=1.075, xanchor="right", showarrow=False,
            font={"size": 11, "color": "#475569"},
        )
    return fig


def make_robot_path_figure(
    simulation_result: dict[str, Any], warehouse_summary: dict[str, Any] | None = None,
    layer_options: dict[str, Any] | None = None, selected_robot_ids: list[str] | None = None,
) -> go.Figure:
    """Render full robot trajectories with replanned segments highlighted."""
    options = _options(layer_options)
    fig = go.Figure()
    viewport = _warehouse_viewport(warehouse_summary) if warehouse_summary else None
    if warehouse_summary:
        _add_warehouse_layers(fig, warehouse_summary, {**options, "show_robots": False}, viewport)
    frames = normalize_simulation_frames(simulation_result)
    paths = _paths(frames)
    if selected_robot_ids is not None:
        selected = set(selected_robot_ids); paths = {key: value for key, value in paths.items() if key in selected}
    elif len(paths) > 5:
        paths = {key: paths[key] for key in list(paths)[:5]}
    if not paths:
        fig.add_annotation(text="没有可绘制的机器人轨迹。", x=.5, y=.5, showarrow=False)
        return fig
    for robot_id, points in paths.items():
        _add_path_segments(fig, robot_id, points, show_legend=True)
        fig.add_trace(go.Scatter(
            x=[points[0][1], points[-1][1]], y=[points[0][2], points[-1][2]], mode="markers",
            name=f"{_short_robot(robot_id)} 起止点", showlegend=False,
            marker={"symbol": ["circle-open", "x"], "size": 12, "color": ["#2563eb", "#111827"], "line": {"width": 2}},
            hovertext=[
                f"{short_id(robot_id, 'robot')} 起点 · 时间步 {points[0][0]}",
                f"{short_id(robot_id, 'robot')} 终点 · 时间步 {points[-1][0]}",
            ],
            hoverinfo="text",
        ))
    _add_event_replan_points(fig, frames)
    _style_map(fig, "机器人完整轨迹：历史 / 当前计划 / 重规划段", viewport or _path_viewport(paths))
    return fig


def make_metrics_bar_chart(metrics: dict[str, Any]) -> go.Figure:
    keys = ["completion_rate", "energy_risk_score", "traffic_severity_score", "rule_compliance_score", "best_score", "game_total_score"]
    fig = go.Figure([go.Bar(
        x=[display_field_name(key) for key in keys],
        y=[float(metrics.get(key, 0) or 0) for key in keys],
    )])
    fig.update_layout(height=360, yaxis_title="归一化值")
    return fig


def make_agent_opinion_chart(opinions: list[dict[str, Any]]) -> go.Figure:
    counts = Counter(str(item.get("position", "unknown")) for item in opinions or []) or Counter({"none": 0})
    fig = go.Figure([go.Bar(
        x=[display_status(key) for key in counts],
        y=list(counts.values()),
    )])
    fig.update_layout(height=320, yaxis_title="意见数量")
    return fig


def make_replan_timeline_figure(simulation_result: dict[str, Any]) -> go.Figure:
    events = simulation_result.get("injected_events", []) if isinstance(simulation_result, dict) else []
    triggers = simulation_result.get("replan_triggers", []) if isinstance(simulation_result, dict) else []
    results = simulation_result.get("replan_results", []) if isinstance(simulation_result, dict) else []
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[e.get("trigger_time", 0) for e in events], y=["事件"] * len(events), mode="markers+text", name="事件", text=[_event_label(e.get("event_type")) for e in events], textposition="top center", marker={"symbol": "star", "size": 13, "color": "#dc2626"}, hovertext=[e.get("description", "") for e in events], hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[t.get("time_step", 0) for t in triggers], y=["触发"] * len(triggers), mode="markers", name="重规划触发", marker={"symbol": "diamond-open", "size": 13, "color": "#f97316"}, hovertext=[t.get("reason", "") for t in triggers], hoverinfo="text"))
    fig.add_trace(go.Scatter(
        x=[_result_time(r, triggers, i) for i, r in enumerate(results)],
        y=["结果"] * len(results),
        mode="markers",
        name="重规划结果",
        marker={
            "symbol": ["circle" if r.get("success") else "x" for r in results],
            "size": 12,
            "color": ["#16a34a" if r.get("success") else "#dc2626" for r in results],
        },
        hovertext=[
            f"重规划编号：{short_id(r.get('replan_id'), 'replan')}<br>"
            f"执行结果：{'成功' if r.get('success') else '失败'}<br>"
            f"是否跳过：{'是' if r.get('skipped', False) else '否'}<br>"
            f"{r.get('skipped_reason') or r.get('explanation') or ''}"
            for r in results
        ],
        hoverinfo="text",
    ))
    fig.update_layout(height=300, title="事件与重规划时间线", xaxis_title="时间步", margin={"l": 35, "r": 20, "t": 55, "b": 35})
    return fig


def _add_warehouse_layers(fig: go.Figure, summary: dict[str, Any], options: dict[str, Any], viewport: tuple[list[float], list[float]], include_robots: bool = True) -> None:
    wm = _warehouse_map(summary)
    fig.add_shape(type="rect", x0=viewport[0][0], x1=viewport[0][1], y0=viewport[1][0], y1=viewport[1][1], fillcolor="#eef4f7", line={"width": 0}, layer="below")
    _add_aisles(fig, wm, viewport)
    if options["show_charging_zones"]: _zone_shapes(fig, wm.get("charging_zones", []), "#fef3c7", "#d97706", 1.05)
    if options["show_workstations"]: _zone_shapes(fig, wm.get("workstations", []), "#dbeafe", "#2563eb", .9)
    if options["show_delivery"]: _zone_shapes(fig, wm.get("delivery_points", []), "#dcfce7", "#16a34a", .72)
    if options["show_congestion"]: _heat_layer(fig, wm.get("congestion_zones", []))
    if options["show_shelves"]: _block_layer(fig, summary.get("shelves", []), "position", "货架", "#9a6a3a", .43, .9)
    if options["show_obstacles"]: _block_layer(fig, wm.get("obstacles", []), "", "不可通行区", "#475569", .45, .30)
    if options["show_narrow_aisles"]: _narrow_aisles(fig, wm.get("narrow_aisles", []))
    all_labels = options["show_all_labels"]
    if options["show_workstations"]: _point_layer(fig, wm.get("workstations", []), "工作站", "#2563eb", "square", 15, "", "WS", all_labels, (-.24, .20))
    if options["show_delivery"]: _point_layer(fig, wm.get("delivery_points", []), "交付点", "#16a34a", "diamond", 15, "", "D", all_labels, (.24, -.20))
    if options["show_chargers"]: _point_layer(fig, summary.get("chargers", []), "充电桩", "#f59e0b", "triangle-up", 16, "position", "C", all_labels)
    if include_robots and options["show_robots"]: _robot_layer(fig, summary.get("robots", []), options["show_labels"])


def _add_aisles(fig: go.Figure, wm: dict[str, Any], viewport: tuple[list[float], list[float]]) -> None:
    rows = sorted({float(item["y"]) for item in wm.get("obstacles", []) if isinstance(item, dict) and item.get("y") is not None})
    boundaries = [viewport[1][0], *rows, viewport[1][1]]
    for y0, y1 in zip(boundaries, boundaries[1:]):
        if y1 - y0 > .8:
            center = (y0 + y1) / 2
            fig.add_shape(type="rect", x0=viewport[0][0], x1=viewport[0][1], y0=center-.32, y1=center+.32, fillcolor="#ffffff", line={"color": "#dbe4ea", "width": .6}, layer="below")


def _zone_shapes(fig: go.Figure, items: list[dict[str, Any]], fill: str, line: str, radius: float) -> None:
    for pos in items or []:
        if isinstance(pos, dict) and pos.get("x") is not None and pos.get("y") is not None:
            x, y = float(pos["x"]), float(pos["y"])
            fig.add_shape(type="rect", x0=x-radius, x1=x+radius, y0=y-radius, y1=y+radius, fillcolor=fill, opacity=.62, line={"color": line, "width": 1, "dash": "dot"}, layer="below")


def _block_layer(fig: go.Figure, items: list[dict[str, Any]], key: str, name: str, color: str, half: float, opacity: float) -> None:
    xs, ys, hover = [], [], []
    for index, item in enumerate(items or []):
        pos = item.get(key, item) if isinstance(item, dict) else {}
        if not isinstance(pos, dict) or pos.get("x") is None or pos.get("y") is None: continue
        x, y = float(pos["x"]), float(pos["y"])
        fig.add_shape(type="rect", x0=x-half, x1=x+half, y0=y-half, y1=y+half, fillcolor=color, opacity=opacity, line={"color": "#334155", "width": 1}, layer="below")
        xs.append(x); ys.append(y); hover.append(_item_hover(item, _item_label(item, index, name), pos))
    if xs: fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name, marker={"size": 14, "opacity": 0}, customdata=hover, hovertemplate="%{customdata}<extra></extra>"))


def _heat_layer(fig: go.Figure, zones: list[dict[str, Any]]) -> None:
    xs = [item["x"] for item in zones if isinstance(item, dict) and item.get("x") is not None]; ys = [item["y"] for item in zones if isinstance(item, dict) and item.get("y") is not None]
    if xs: fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="拥堵热力", marker={"size": 38, "color": "#ef4444", "opacity": .18, "line": {"width": 0}}, hovertemplate="拥堵区域 (%{x}, %{y})<extra></extra>"))


def _narrow_aisles(fig: go.Figure, aisles: list[list[dict[str, Any]]]) -> None:
    for index, aisle in enumerate(aisles or []):
        xs, ys, _, hover = _positions(aisle, "")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="窄通道" if index == 0 else f"窄通道 {index+1}", legendgroup="narrow", showlegend=index == 0, line={"color": "#7c2d12", "dash": "dot", "width": 3}, hovertext=hover, hoverinfo="text"))


def _point_layer(fig: go.Figure, items: list[dict[str, Any]], name: str, color: str, symbol: str, size: int, key: str = "position", prefix: str | None = None, show_text: bool = False, visual_offset: tuple[float, float] = (0, 0)) -> None:
    xs, ys, labels, hover = _positions(items, key, prefix, visual_offset, True)
    if xs: fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text" if show_text else "markers", name=name, text=labels if show_text else None, textposition=_label_positions(len(xs)), customdata=hover, hovertemplate="%{customdata}<extra></extra>", marker={"symbol": symbol, "size": size, "color": color, "line": {"width": 1.3, "color": "#111827"}}))


def _robot_layer(fig: go.Figure, robots: list[dict[str, Any]], show_labels: bool) -> None:
    xs, ys, labels, hover, colors = [], [], [], [], []
    for robot in robots or []:
        pos = robot.get("position", {})
        if not isinstance(pos, dict) or pos.get("x") is None or pos.get("y") is None: continue
        robot_id = str(robot.get("robot_id", "robot")); xs.append(pos["x"]); ys.append(pos["y"]); labels.append(_short_robot(robot_id)); colors.append(_robot_color(robot))
        hover.append(
            f"机器人：{short_id(robot_id, 'robot')}<br>"
            f"状态：{display_status(robot.get('status'))}<br>"
            f"剩余电量：{robot.get('battery', '-')}<br>"
            f"当前任务：{short_id(robot.get('current_task_id') or robot.get('assigned_task_id'), 'task')}"
        )
    if xs: fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text" if show_labels else "markers", name="机器人", text=labels if show_labels else None, textposition=_label_positions(len(xs)), hovertext=hover, hoverinfo="text", marker={"size": 16, "color": colors, "line": {"width": 2, "color": "white"}}))


def _add_task_targets(fig: go.Figure, orders: list[dict[str, Any]], show_text: bool) -> None:
    pickup = [{"id": item.get("order_id"), "position": item.get("pickup_location"), "status": item.get("status")} for item in orders or []]
    delivery = [{"id": item.get("order_id"), "position": item.get("delivery_location"), "status": item.get("status")} for item in orders or []]
    _point_layer(fig, pickup, "任务取货点", "#0284c7", "square-open", 11, prefix="P", show_text=show_text)
    _point_layer(fig, delivery, "任务交付目标", "#16a34a", "diamond-open", 11, prefix="T", show_text=show_text)


def _dynamic_traces(
    frame: dict[str, Any],
    options: dict[str, Any],
    history_frames: list[dict[str, Any]] | None = None,
) -> list[go.Scatter]:
    robots = frame.get("robots", []) if options["show_robots"] else []
    event_robot_ids = {str(rid) for event in frame.get("active_events", []) if isinstance(event, dict) for rid in event.get("affected_robot_ids", [])}
    path_robot_ids = set(_path_robot_ids(frame, options))
    selected_robot_ids = _selected_robot_ids(options)
    show_robot_labels = bool(options.get("show_labels", True))
    rx, ry, labels, hover, colors, symbols, sizes, borders = [], [], [], [], [], [], [], []
    for robot in robots:
        if robot.get("x") is None or robot.get("y") is None: continue
        robot_id = str(robot.get("robot_id")); status = str(robot.get("status", "")).lower()
        important = robot_id in event_robot_ids or robot_id in selected_robot_ids or robot_id in path_robot_ids
        rx.append(robot["x"]); ry.append(robot["y"]); labels.append(
            _short_robot(robot_id)
            if show_robot_labels and (important or options["show_all_labels"])
            else ""
        )
        hover.append(
            f"机器人：{short_id(robot_id, 'robot')}<br>"
            f"状态：{display_status(robot.get('status'))}<br>"
            f"任务：{short_id(robot.get('task_id'), 'task')}<br>"
            f"阶段：{_task_phase(robot.get('task_phase'))}<br>"
            f"剩余电量：{robot.get('battery')}<br>"
            f"下一目标：{_target(robot.get('next_target'))}<br>"
            f"执行方案：{display_ref(frame.get('plan_id'), 'plan')}"
        )
        fault = robot.get("blocked") or status == "fault"; colors.append(_robot_color(robot)); symbols.append("x" if fault else "triangle-up" if status in {"busy", "moving"} else "circle"); sizes.append(23 if important else 17); borders.append("#dc2626" if fault or robot_id in event_robot_ids else "white")
    events = _event_points(frame) if options["show_events"] else ([], [], [], [])
    replans = _replan_points(frame) if options["show_replans"] else ([], [], [], [])
    path_robots = [robot for robot in robots if str(robot.get("robot_id")) in path_robot_ids]
    pickup, delivery = _task_points(frame, options, path_robots); affected = (events[0], events[1], [f"受影响区域<br>{item}" for item in events[3]])
    show_event_text = options.get("show_labels", True) and not options.get("lightweight_mode", True)
    traces = [
        go.Scatter(x=rx, y=ry, mode="markers+text" if show_robot_labels else "markers", name="机器人", text=labels if show_robot_labels else None, textposition=_label_positions(len(rx)), customdata=hover, hovertemplate="%{customdata}<extra></extra>", marker={"size": sizes, "color": colors, "symbol": symbols, "line": {"width": 2.5, "color": borders}}),
        go.Scatter(x=events[0], y=events[1], mode="markers+text" if show_event_text else "markers", name="异常事件", text=events[2] if show_event_text else None, textposition="top center", hovertext=events[3], hoverinfo="text", marker={"size": 22, "color": "#dc2626", "symbol": "star", "line": {"width": 1.5, "color": "#7f1d1d"}}),
        go.Scatter(x=replans[0], y=replans[1], mode="markers+text" if show_event_text else "markers", name="重规划", text=replans[2] if show_event_text else None, textposition="bottom center", hovertext=replans[3], hoverinfo="text", marker={"size": 20, "color": "#f97316", "symbol": "diamond-open", "line": {"width": 2, "color": "#9a3412"}}),
        _current_path_trace(path_robots, options, frame),
        go.Scatter(x=pickup[0], y=pickup[1], mode="markers", name="当前取货点", marker={"size": 11, "symbol": "square-open", "color": "#0284c7", "line": {"width": 2}}, hovertext=pickup[2], hoverinfo="text"),
        go.Scatter(x=delivery[0], y=delivery[1], mode="markers", name="当前交付点", marker={"size": 12, "symbol": "diamond-open", "color": "#16a34a", "line": {"width": 2}}, hovertext=delivery[2], hoverinfo="text"),
        go.Scatter(x=affected[0], y=affected[1], mode="markers", name="事件影响区", showlegend=False, marker={"size": 42, "color": "#ef4444", "opacity": .13, "line": {"width": 1, "color": "#ef4444"}}, hoverinfo="skip"),
    ]
    if options.get("show_history_paths"):
        traces.extend(_rolling_history_traces(history_frames or [frame], options))
    return traces


def _current_path_trace(
    robots: list[dict[str, Any]],
    options: dict[str, Any],
    frame: dict[str, Any] | None = None,
) -> go.Scatter:
    xs, ys, hover = [], [], []
    frame = frame or {}
    replan_result = frame.get("active_replan_result") or {}
    replan_highlight = bool(
        frame.get("replan_triggered")
        and isinstance(replan_result, dict)
        and replan_result.get("success")
        and not replan_result.get("skipped")
    )
    if options["show_next_targets"] or options["show_current_path"]:
        for robot in robots:
            target = robot.get("next_target")
            if not isinstance(target, dict) or target.get("x") is None or target.get("y") is None: continue
            xs.extend([robot.get("x"), target["x"], None]); ys.extend([robot.get("y"), target["y"], None]); label = f"{_short_robot(str(robot.get('robot_id')))} → {_target(target)}"
            if replan_highlight:
                label += (
                    f"<br>重规划：{short_id(replan_result.get('old_plan_id'), 'plan')} "
                    f"→ {short_id(replan_result.get('new_plan_id'), 'plan')}"
                )
            hover.extend([label, label, ""])
    if options["show_current_path"]:
        mode = "lines+markers" if options["show_next_targets"] else "lines"
    else:
        mode = "markers"
        xs = [xs[index] for index in range(1, len(xs), 3)]
        ys = [ys[index] for index in range(1, len(ys), 3)]
        hover = [hover[index] for index in range(1, len(hover), 3)]
    color = "#f97316" if replan_highlight else "#0f766e"
    return go.Scatter(
        x=xs,
        y=ys,
        mode=mode,
        name="重规划后当前路径" if replan_highlight else "当前执行路径",
        line={"width": 2.5, "color": color, "dash": "dash" if replan_highlight else "solid"},
        marker={"size": 7, "symbol": "diamond", "color": color},
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
    )


def _rolling_history_traces(
    frames: list[dict[str, Any]],
    options: dict[str, Any],
) -> list[go.Scatter]:
    """Build bounded past-only trails so animation never reveals future routes."""

    paths = _paths(frames)
    selected = (
        set(_path_robot_ids(frames[-1], options))
        if frames and options.get("path_scope") != "all" and not options.get("show_all_paths")
        else set(paths)
    )
    grouped: dict[bool, tuple[list[Any], list[Any], list[Any]]] = {
        False: ([], [], []),
        True: ([], [], []),
    }
    for robot_id, full_points in paths.items():
        if robot_id not in selected or len(full_points) < 2:
            continue
        initial_plan = full_points[0][4]
        points = full_points[-40:]
        for segment in _path_segments(points):
            replanned = segment[-1][4] != initial_plan
            xs, ys, history_hover = grouped[replanned]
            xs.extend([point[1] for point in segment] + [None])
            ys.extend([point[2] for point in segment] + [None])
            history_hover.extend(
                [
                    f"机器人：{short_id(robot_id, 'robot')}<br>"
                    f"时间步：{point[0]}<br>"
                    f"方案：{short_id(point[4], 'plan')}<br>"
                    f"任务：{short_id(point[3], 'task')}"
                    for point in segment
                ]
                + [""]
            )
    traces = []
    for replanned, name, color, width, dash, opacity in [
        (False, "历史路径参考", "#94a3b8", 1.0, "dot", .22),
        (True, "重规划新路径", "#f97316", 2.0, "dash", .72),
    ]:
        xs, ys, history_hover = grouped[replanned]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=name,
                legendgroup="replanned_paths" if replanned else "history_paths",
                line={"width": width, "dash": dash, "color": color},
                opacity=opacity,
                customdata=history_hover,
                hovertemplate="%{customdata}<extra></extra>" if replanned else None,
                hoverinfo=None if replanned else "skip",
            )
        )
    return traces


def _task_points(frame: dict[str, Any], options: dict[str, Any], path_robots: list[dict[str, Any]]):
    pickup = ([], [], []); delivery = ([], [], [])
    if not options.get("show_next_targets", True):
        return pickup, delivery
    robot_ids = {str(robot.get("robot_id")) for robot in path_robots}
    task_ids = {str(robot.get("task_id")) for robot in path_robots if robot.get("task_id")}
    for task in frame.get("task_states", []):
        if str(task.get("status", "")).lower() in {"completed", "failed"}: continue
        if options.get("lightweight_mode", True) and options.get("path_scope") != "all":
            assigned = str(task.get("assigned_robot_id") or task.get("robot_id") or "")
            if assigned not in robot_ids and str(task.get("task_id")) not in task_ids:
                continue
        for target, key, label in [(pickup, "pickup_location", "取货"), (delivery, "delivery_location", "交付")]:
            pos = task.get(key)
            if isinstance(pos, dict) and pos.get("x") is not None and pos.get("y") is not None:
                target[0].append(pos["x"])
                target[1].append(pos["y"])
                target[2].append(
                    f"{short_id(task.get('task_id'), 'task')} · {label}<br>"
                    f"状态：{display_status(task.get('status'))}<br>"
                    f"阶段：{_task_phase(task.get('phase'))}"
                )
    return pickup, delivery


def _add_path_history(fig: go.Figure, frames: list[dict[str, Any]], options: dict[str, Any]) -> None:
    if not (options["show_paths"] or options["show_history_paths"] or options["show_all_paths"]): return
    paths = _paths(frames)
    selected = set(_path_robot_ids(frames[0], options)) if frames and options.get("path_scope") != "all" and not options.get("show_all_paths") else set(paths)
    grouped: dict[bool, tuple[list[Any], list[Any], list[Any]]] = {
        False: ([], [], []), True: ([], [], []),
    }
    for robot_id, points in paths.items():
        if robot_id not in selected or len(points) < 2:
            continue
        initial_plan = points[0][4]
        for segment in _path_segments(points):
            replanned = segment[-1][4] != initial_plan
            xs, ys, hover = grouped[replanned]
            xs.extend([p[1] for p in segment] + [None])
            ys.extend([p[2] for p in segment] + [None])
            hover.extend([
                f"机器人：{short_id(robot_id, 'robot')}<br>"
                f"时间步：{p[0]}<br>"
                f"方案：{short_id(p[4], 'plan')}<br>"
                f"任务：{short_id(p[3], 'task')}"
                for p in segment
            ] + [""])
    for replanned, name, color, width, dash, opacity in [
        (False, "历史路径参考", "#94a3b8", 1.0, "dot", .22),
        (True, "重规划新路径", "#f97316", 2.0, "dash", .72),
    ]:
        xs, ys, hover = grouped[replanned]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name, legendgroup="replanned_paths" if replanned else "history_paths", line={"width": width, "dash": dash, "color": color}, opacity=opacity, customdata=hover, hovertemplate="%{customdata}<extra></extra>" if replanned else None, hoverinfo=None if replanned else "skip"))


def _paths(frames: list[dict[str, Any]]) -> dict[str, list[tuple[int, float, float, str | None, str | None]]]:
    paths: dict[str, list[tuple[int, float, float, str | None, str | None]]] = defaultdict(list)
    for frame in frames:
        for robot in frame.get("robots", []):
            if robot.get("x") is not None and robot.get("y") is not None: paths[str(robot.get("robot_id"))].append((frame["time_step"], float(robot["x"]), float(robot["y"]), robot.get("task_id"), frame.get("plan_id")))
    return paths


def _add_path_segments(fig: go.Figure, robot_id: str, points: list[tuple[int, float, float, str | None, str | None]], show_legend: bool) -> None:
    if len(points) < 2: return
    initial_plan = points[0][4]
    for index, segment in enumerate(_path_segments(points)):
        replanned = segment[-1][4] != initial_plan
        fig.add_trace(go.Scatter(
            x=[p[1] for p in segment],
            y=[p[2] for p in segment],
            mode="lines",
            name=f"{_short_robot(robot_id)} {'重规划路径' if replanned else '历史路径'}",
            legendgroup="replanned_paths" if replanned else "history_paths",
            showlegend=show_legend and index == 0,
            line={
                "width": 2.2 if replanned else 1.1,
                "dash": "dash" if replanned else "dot",
                "color": "#f97316" if replanned else "#94a3b8",
            },
            opacity=.78 if replanned else .28,
            hovertext=[
                f"机器人：{short_id(robot_id, 'robot')}<br>"
                f"时间步：{p[0]}<br>"
                f"方案：{short_id(p[4], 'plan')}<br>"
                f"任务：{short_id(p[3], 'task')}"
                for p in segment
            ],
            hoverinfo="text",
        ))


def _path_segments(points: list[tuple[int, float, float, str | None, str | None]]) -> list[list[tuple[int, float, float, str | None, str | None]]]:
    segments = [[points[0]]]
    for point in points[1:]:
        if point[4] != segments[-1][-1][4]:
            segments.append([segments[-1][-1], point])
        else:
            segments[-1].append(point)
    return segments


def _add_event_replan_points(fig: go.Figure, frames: list[dict[str, Any]]) -> None:
    events, replans = [], []
    for frame in frames:
        ep = _event_points(frame); rp = _replan_points(frame); events.extend(zip(*ep)); replans.extend(zip(*rp))
    for name, points, symbol, color in [("异常事件", events, "star", "#dc2626"), ("重规划点", replans, "diamond-open", "#f97316")]:
        if points: fig.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], mode="markers", name=name, marker={"size": 15, "symbol": symbol, "color": color, "line": {"width": 2, "color": color}}, customdata=[p[3] for p in points], hovertemplate="%{customdata}<extra></extra>"))


def _event_points(frame: dict[str, Any]):
    robots = {str(r.get("robot_id")): r for r in frame.get("robots", [])}; xs, ys, labels, hover = [], [], [], []
    for event in frame.get("active_events", []):
        if not isinstance(event, dict): continue
        metadata = event.get("metadata", {}) if isinstance(event.get("metadata"), dict) else {}; pos = event.get("position") or metadata.get("position") or metadata.get("blocked_position")
        affected = event.get("affected_robot_ids") or []; robot = next((robots.get(str(rid)) for rid in affected if robots.get(str(rid))), None)
        if not isinstance(pos, dict): pos = {"x": robot.get("x"), "y": robot.get("y")} if robot else None
        if not isinstance(pos, dict) or pos.get("x") is None or pos.get("y") is None: continue
        xs.append(pos["x"])
        ys.append(pos["y"])
        labels.append(_event_label(event.get("event_type")))
        hover.append(
            f"事件：{short_id(event.get('event_id'), 'event')}<br>"
            f"类型：{_event_label(event.get('event_type'))}<br>"
            f"{event.get('description', '')}"
        )
    return xs, ys, labels, hover


def _replan_points(frame: dict[str, Any]):
    if not frame.get("replan_triggered"): return [], [], [], []
    trigger = frame.get("active_replan_trigger") or {}; result = frame.get("active_replan_result") or {}; robots = {str(r.get("robot_id")): r for r in frame.get("robots", [])}; affected = trigger.get("affected_robot_ids") or []
    robot = next((robots.get(str(rid)) for rid in affected if robots.get(str(rid))), None) or (frame.get("robots") or [None])[0]
    if not robot or robot.get("x") is None or robot.get("y") is None: return [], [], [], []
    applied = (result.get("metadata") or {}).get("execution_plan_applied"); label = "重规划已应用" if applied else "重规划建议"
    return [robot["x"]], [robot["y"]], [label], [
        f"{label}<br>"
        f"重规划编号：{short_id(result.get('replan_id'), 'replan')}<br>"
        f"原方案：{short_id(result.get('old_plan_id'), 'plan')}<br>"
        f"新方案：{short_id(result.get('new_plan_id'), 'plan')}<br>"
        f"执行结果：{'成功' if result.get('success') else '失败'}<br>"
        f"是否跳过：{'是' if result.get('skipped', False) else '否'}"
    ]


def _positions(items: list[dict[str, Any]], key: str = "position", prefix: str | None = None, offset: tuple[float, float] = (0, 0), spread: bool = False):
    xs, ys, labels, hover = [], [], [], []; occupied: Counter[tuple[float, float]] = Counter(); offsets = [(0, 0), (.16, .16), (-.16, .16), (.16, -.16), (-.16, -.16)]
    for index, item in enumerate(items or []):
        pos = item.get(key, item) if isinstance(item, dict) else {}
        if not isinstance(pos, dict) or pos.get("x") is None or pos.get("y") is None: continue
        lx, ly = float(pos["x"]), float(pos["y"]); duplicate = occupied[(lx, ly)]; occupied[(lx, ly)] += 1; dx, dy = offsets[duplicate % len(offsets)] if spread else (0, 0)
        xs.append(lx + offset[0] + dx)
        ys.append(ly + offset[1] + dy)
        label = _item_label(item, index, prefix)
        labels.append(label)
        hover.append(
            _item_hover(item, label, pos)
            + (
                f"<br>显示偏移：({offset[0]+dx:+.2f}, {offset[1]+dy:+.2f})"
                if offset != (0, 0) or duplicate
                else ""
            )
        )
    return xs, ys, labels, hover


def _item_label(item: dict[str, Any], index: int, prefix: str | None) -> str:
    return f"{prefix}{index+1}" if prefix else str(item.get("robot_id") or item.get("shelf_id") or item.get("charger_id") or item.get("label") or item.get("id") or index+1)


def _item_hover(item: dict[str, Any], label: str, pos: dict[str, Any]) -> str:
    parts = [label, f"逻辑坐标：({pos.get('x')}, {pos.get('y')})"]
    for key in ["shelf_id", "product_id", "item_ids", "charger_id", "status", "charging_rate", "occupied"]:
        if key in item:
            value = display_status(item.get(key)) if key == "status" else item.get(key)
            parts.append(f"{display_field_name(key)}：{value}")
    return "<br>".join(parts)


def _warehouse_map(summary: dict[str, Any] | None) -> dict[str, Any]:
    value = (summary or {}).get("warehouse_map") or (summary or {}).get("map") or {}
    return value if isinstance(value, dict) else {}


def _options(options: dict[str, Any] | None) -> dict[str, Any]: return {**DEFAULT_LAYER_OPTIONS, **(options or {})}


def _style_map(fig: go.Figure, title: str, viewport: tuple[list[float], list[float]]) -> None:
    span = max(viewport[0][1]-viewport[0][0], viewport[1][1]-viewport[1][0]); dtick = 1 if span <= 32 else max(2, round(span/16))
    fig.update_layout(title={"text": title, "x": .01, "xanchor": "left"}, height=720, plot_bgcolor="#eef4f7", paper_bgcolor="white", xaxis={"title": "仓库横向坐标", "range": viewport[0], "dtick": dtick, "gridcolor": "rgba(148,163,184,.20)", "zeroline": False}, yaxis={"title": "仓库纵向坐标", "range": viewport[1], "scaleanchor": "x", "dtick": dtick, "gridcolor": "rgba(148,163,184,.20)", "zeroline": False}, legend={"orientation": "h", "yanchor": "bottom", "y": -.24, "x": 0, "groupclick": "toggleitem"}, hovermode="closest", dragmode="pan", margin={"l": 48, "r": 28, "t": 72, "b": 125})


def _warehouse_viewport(summary: dict[str, Any] | None):
    wm = _warehouse_map(summary); xs, ys = [], []
    sources = [(wm.get("obstacles", []), ""), (wm.get("workstations", []), ""), (wm.get("delivery_points", []), ""), (wm.get("charging_zones", []), ""), ((summary or {}).get("shelves", []), "position"), ((summary or {}).get("robots", []), "position"), ((summary or {}).get("chargers", []), "position"), ((summary or {}).get("orders", []), "pickup_location"), ((summary or {}).get("orders", []), "delivery_location")]
    for items, key in sources:
        for item in items or []:
            pos = item.get(key, item) if isinstance(item, dict) else {}
            if isinstance(pos, dict) and pos.get("x") is not None and pos.get("y") is not None: xs.append(float(pos["x"])); ys.append(float(pos["y"]))
    for aisle in wm.get("narrow_aisles", []):
        for pos in aisle:
            if isinstance(pos, dict): xs.append(float(pos.get("x", 0))); ys.append(float(pos.get("y", 0)))
    if not xs or not ys: return [-1, max(_num(wm.get("width")), 10)+1], [-1, max(_num(wm.get("height")), 10)+1]
    padx, pady = max(1.2, (max(xs)-min(xs))*.06), max(1.2, (max(ys)-min(ys))*.06)
    return [min(xs)-padx, max(xs)+padx], [min(ys)-pady, max(ys)+pady]


def _frames_viewport(frames):
    xs = [float(r["x"]) for f in frames for r in f.get("robots", []) if r.get("x") is not None]; ys = [float(r["y"]) for f in frames for r in f.get("robots", []) if r.get("y") is not None]
    return ([min(xs)-2, max(xs)+2], [min(ys)-2, max(ys)+2]) if xs and ys else ([0, 10], [0, 10])


def _path_viewport(paths):
    xs = [p[1] for values in paths.values() for p in values]; ys = [p[2] for values in paths.values() for p in values]
    return ([min(xs)-2, max(xs)+2], [min(ys)-2, max(ys)+2]) if xs and ys else ([0, 10], [0, 10])


def _sample_frames(frames, maximum):
    if len(frames) <= maximum: return frames
    required = {0, len(frames)-1}
    task_changes: set[int] = set()
    robot_changes: set[int] = set()
    previous_completed = previous_failed = previous_robot_state = ()
    for index, frame in enumerate(frames):
        completed = tuple(sorted(map(str, frame.get("completed_tasks", [])))); failed = tuple(sorted(map(str, frame.get("failed_tasks", []))))
        robot_state = tuple(sorted(
            (
                str(robot.get("robot_id")), str(robot.get("status")), str(robot.get("task_id")),
                str(robot.get("task_phase")), bool(robot.get("blocked")), bool(robot.get("task_replanned")),
            )
            for robot in frame.get("robots", [])
            if isinstance(robot, dict)
        ))
        if frame.get("active_events") or frame.get("replan_triggered"):
            required.add(index)
        if completed != previous_completed or failed != previous_failed:
            task_changes.add(index)
        if robot_state != previous_robot_state:
            robot_changes.add(index)
        previous_completed, previous_failed, previous_robot_state = completed, failed, robot_state
    target = min(
        maximum,
        max(len(required), maximum if maximum <= 40 else round(maximum * .92)),
    )
    selected = set(_evenly_pick(sorted(required), min(target, len(required))))
    for priority_group in (task_changes, robot_changes, set(range(len(frames)))):
        remaining = target - len(selected)
        if remaining <= 0:
            break
        candidates = sorted(priority_group - selected)
        selected.update(_evenly_pick(candidates, min(remaining, len(candidates))))
    return [frames[index] for index in sorted(selected)]


def _evenly_pick(indices: list[int], count: int) -> list[int]:
    if count <= 0 or not indices:
        return []
    if count >= len(indices):
        return indices
    if count == 1:
        return [indices[0]]
    positions = {
        round(step * (len(indices) - 1) / (count - 1))
        for step in range(count)
    }
    return [indices[position] for position in sorted(positions)]


def _play_button(label, duration): return {"label": label, "method": "animate", "args": [None, {"frame": {"duration": duration, "redraw": False}, "fromcurrent": True, "transition": {"duration": min(100, duration//3)}}]}


def _path_robot_ids(frame: dict[str, Any], options: dict[str, Any]) -> list[str]:
    robots = [robot for robot in frame.get("robots", []) if isinstance(robot, dict) and robot.get("robot_id")]
    all_ids = [str(robot.get("robot_id")) for robot in robots]
    selected = [robot_id for robot_id in _selected_robot_ids(options) if robot_id in all_ids]
    event_ids = []
    for event in frame.get("active_events", []):
        if not isinstance(event, dict):
            continue
        for robot_id in event.get("affected_robot_ids", []):
            value = str(robot_id)
            if value in all_ids and value not in event_ids:
                event_ids.append(value)
    active_ids = [
        str(robot.get("robot_id"))
        for robot in robots
        if robot.get("task_id") or str(robot.get("status", "")).lower() in {"busy", "moving", "executing", "charging", "fault", "blocked"}
    ]
    scope = str(options.get("path_scope") or "active")
    if scope == "all" or options.get("show_all_paths"):
        return all_ids
    if scope == "selected":
        return selected or event_ids[:1] or active_ids[:1] or all_ids[:1]
    if scope == "event":
        return event_ids or selected[:1] or active_ids[:1] or all_ids[:1]
    return event_ids or selected[:1] or active_ids[:1] or all_ids[:1]


def _selected_robot_ids(options: dict[str, Any]) -> list[str]:
    values = options.get("selected_robot_ids")
    selected = [str(value) for value in values if value] if isinstance(values, (list, tuple, set)) else []
    single = options.get("selected_robot_id")
    if single and str(single) not in selected:
        selected.append(str(single))
    return selected


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _simulation_title(frame):
    event = "、".join(
        _event_label(item.get("event_type"))
        for item in frame.get("active_events", [])
        if isinstance(item, dict)
    ) or "无"
    raw_replan = (frame.get("active_replan_result") or {}).get("replan_id")
    replan = short_id(raw_replan, "replan") if raw_replan else (
        "触发中" if frame.get("replan_triggered") else "无"
    )
    return (
        f"动态数字孪生 · 时间步 {frame.get('time_step')} · "
        f"方案 {short_id(frame.get('plan_id'), 'plan')} · "
        f"事件 {event} · 重规划 {replan}"
    )


def _result_time(result, triggers, index):
    metadata = result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}
    return metadata.get("time_step") if metadata.get("time_step") is not None else triggers[index].get("time_step", index) if index < len(triggers) else index


def _label_positions(count):
    choices = ["top center", "bottom center", "middle right", "middle left"]
    return [choices[index % 4] for index in range(count)]


def _task_phase(value): return {"pending": "待执行", "to_pickup": "前往取货", "to_delivery": "配送中", "waiting": "等待", "charging": "充电中", "fault": "故障", "completed": "已完成", "failed": "失败"}.get(str(value), str(value or "未知"))
def _target(value): return f"({value.get('x', '-')}, {value.get('y', '-')})" if isinstance(value, dict) else "-"
def _robot_color(robot):
    status = str(robot.get("status", "")).lower()
    if robot.get("blocked") or status == "fault": return "#dc2626"
    if status == "charging": return "#f59e0b"
    if status == "idle": return "#94a3b8"
    if status in {"busy", "moving", "executing"}: return "#16a34a"
    return "#2563eb"
def _short_robot(robot_id):
    text = str(robot_id); return f"R{text.split('_')[-1][-3:]}" if text.lower().startswith("robot_") else text if len(text) <= 7 else text[-7:]
def _event_label(value): return display_event_name(value)
def _num(value):
    try: return float(value or 0)
    except (TypeError, ValueError): return 0.0
