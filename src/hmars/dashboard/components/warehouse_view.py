"""Warehouse dashboard component."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.charts import DEFAULT_LAYER_OPTIONS, make_warehouse_map_figure
from hmars.dashboard.components.status_cards import render_status_cards
from hmars.dashboard.components.digital_twin_views import warehouse_layer_controls
from hmars.dashboard.data_adapters import extract_warehouse_summary
from hmars.dashboard.layout import render_json_expander, render_warning_box


def render_warehouse_view(client: HmarsApiClient, data_dir: str = "data/sample") -> None:
    """Render warehouse summary and layered map."""

    st.markdown(
        "本页展示 H-MARS 的输入数据。后续所有任务生成、机器人分配、路径规划、充电分析、规则审查和仿真验证，"
        "都基于这里的仓库地图、机器人、订单、货架和充电资源。"
    )
    response = client.warehouse_summary(data_dir)
    if not response["success"]:
        render_warning_box(response["error"] or "无法加载仓库摘要。")
        return
    summary = extract_warehouse_summary(response)
    render_status_cards(summary)
    _render_summary_metrics(summary)
    layer_options = warehouse_layer_controls()
    st.plotly_chart(make_warehouse_map_figure(summary, layer_options=layer_options), use_container_width=True, key="warehouse_layered_map")
    st.caption(
        "图例说明：工作站 / 作业处理点用于分拣、打包、复核、入库/出库交接等作业；"
        "订单交付点 / 任务终点表示调度任务最终送达位置；充电区域表示补电等待区域；充电桩是实际设备点位。"
    )
    _render_resource_tables(summary)
    compact = {key: value for key, value in summary.items() if key not in {"robots", "orders", "chargers", "shelves", "warehouse_map"}}
    st.dataframe(pd.DataFrame([compact]), use_container_width=True)
    render_json_expander("仓库摘要 JSON", summary)


def _render_summary_metrics(summary: dict) -> None:
    warehouse_map = summary.get("warehouse_map", {}) if isinstance(summary.get("warehouse_map"), dict) else {}
    cols = st.columns(6)
    cols[0].metric("地图大小", summary.get("map_size", f"{warehouse_map.get('width', '-')} x {warehouse_map.get('height', '-')}"))
    cols[1].metric("货架数量", summary.get("shelf_count", len(summary.get("shelves", []))))
    cols[2].metric("机器人数量", summary.get("robot_count", len(summary.get("robots", []))))
    cols[3].metric("订单数量", summary.get("order_count", len(summary.get("orders", []))))
    cols[4].metric("充电桩数量", summary.get("charger_count", len(summary.get("chargers", []))))
    cols[5].metric("工作站数量", len(warehouse_map.get("workstations", [])))


def _render_layer_controls() -> dict[str, bool]:
    with st.expander("地图图层开关", expanded=False):
        col1, col2, col3 = st.columns(3)
        options = {
            "show_robots": col1.checkbox("显示机器人", value=DEFAULT_LAYER_OPTIONS["show_robots"]),
            "show_shelves": col1.checkbox("显示货架", value=DEFAULT_LAYER_OPTIONS["show_shelves"]),
            "show_obstacles": col1.checkbox("显示障碍物", value=DEFAULT_LAYER_OPTIONS["show_obstacles"]),
            "show_workstations": col1.checkbox("显示工作站", value=DEFAULT_LAYER_OPTIONS["show_workstations"]),
            "show_delivery": col2.checkbox("显示订单交付点", value=DEFAULT_LAYER_OPTIONS["show_delivery"]),
            "show_chargers": col2.checkbox("显示充电桩", value=DEFAULT_LAYER_OPTIONS["show_chargers"]),
            "show_charging_zones": col2.checkbox("显示充电区域", value=DEFAULT_LAYER_OPTIONS["show_charging_zones"]),
            "show_congestion": col2.checkbox("显示拥堵区域", value=DEFAULT_LAYER_OPTIONS["show_congestion"]),
            "show_narrow_aisles": col3.checkbox("显示窄通道", value=DEFAULT_LAYER_OPTIONS["show_narrow_aisles"]),
            "show_all_labels": col3.checkbox("显示全部标签", value=DEFAULT_LAYER_OPTIONS["show_all_labels"]),
        }
    return options


def _render_resource_tables(summary: dict) -> None:
    if summary.get("robots"):
        st.subheader("机器人资源表")
        st.dataframe(pd.DataFrame(summary["robots"]), use_container_width=True)
    if summary.get("orders"):
        st.subheader("订单表")
        st.dataframe(pd.DataFrame(summary["orders"]), use_container_width=True)
    if summary.get("chargers"):
        st.subheader("充电桩表")
        st.dataframe(pd.DataFrame(summary["chargers"]), use_container_width=True)
