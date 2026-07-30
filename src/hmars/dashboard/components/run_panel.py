"""Run control panel."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.components.plan_view import render_plan_view
from hmars.dashboard.components.status_cards import render_run_summary_cards, render_simulation_summary_cards
from hmars.dashboard.components.llm_status_view import (
    llm_source_rows,
    render_llm_connection_result,
    render_llm_run_banner,
    render_run_quality_alerts,
)
from hmars.dashboard.data_adapters import extract_best_plan_from_full_run, extract_simulation_summary
from hmars.dashboard.layout import render_error_box, render_json_expander, render_success_box
from hmars.dashboard.plan_display import plan_display_fields
from hmars.dashboard.session_state import (
    get_active_full_run_id,
    set_active_full_run_id,
    set_last_full_run_result,
)
from hmars.presentation.display_labels import (
    display_agent_name,
    display_field_name,
    display_ref,
    display_status,
    display_strategy_name,
    project_display_text,
    short_id,
)


STATUS_LABELS = {
    "manual_review": "需要人工复核",
    "approved": "已批准执行",
    "approved_with_warnings": "已批准，保留风险提示",
    "rejected": "已拒绝",
    "judge_resolved": "裁决已完成",
}


def _status_label(value: object) -> str:
    return display_status(value)


def _source_rows_from_metadata(metadata: dict) -> list[dict]:
    """Build compact per-agent LLM status rows from full-run metadata."""

    agent_sources = metadata.get("agent_llm_sources", {}) if isinstance(metadata, dict) else {}
    failed_agents = set(metadata.get("real_api_failed_agents", []) if isinstance(metadata, dict) else [])
    fallback_agents = set(metadata.get("mock_fallback_agents", []) if isinstance(metadata, dict) else [])
    llm_error = metadata.get("llm_last_error") if isinstance(metadata, dict) else None
    llm_model = metadata.get("llm_model") if isinstance(metadata, dict) else None
    rows = []
    for agent, source in agent_sources.items():
        source_text = str(source)
        error = llm_error if agent in failed_agents or source_text.endswith("_failed") else None
        rows.append(
            {
                "智能体": display_agent_name(agent),
                "LLM 来源": _source_label(source_text),
                "调用状态": "成功 ✅" if source_text == "real_api" else "失败 ❌",
                "错误摘要": _short_error(error),
                "模型名称": llm_model,
                "是否回退": "是" if agent in fallback_agents else "否",
                "_raw_error": error,
            }
        )
    return rows


def _render_llm_error_details(rows: list[dict]) -> None:
    """Render long LLM errors in expanders so the page stays readable."""

    for row in rows:
        error = row.get("_raw_error")
        if error:
            with st.expander(f"{row.get('智能体')} 错误原因", expanded=False):
                st.code(str(error), language="text")


def _source_label(source: str) -> str:
    labels = {
        "real_api": "真实 API",
        "real_api_failed": "真实 API 调用失败",
        "mock_fallback": "Mock 备用模式",
        "not_called": "未调用",
        "unknown": "未知",
    }
    return labels.get(source, source)


def _short_error(error: object, limit: int = 120) -> str:
    if not error:
        return ""
    text = str(error)
    return text if len(text) <= limit else text[:limit] + "..."


def render_run_panel(client: HmarsApiClient) -> None:
    """Render controls for a full H-MARS run."""

    st.markdown(
        "**运行流程：** 数据加载 -> 任务生成 -> 候选方案 -> 路径规划 -> 交通分析 -> "
        "充电分析 -> 规则检查 -> 评分裁决 -> 仿真 -> 报告。"
    )
    user_goal = st.text_area("调度目标", "Generate an optimized warehouse robot scheduling plan.")
    data_dir = st.text_input("数据目录", "data/sample")
    col1, col2, col3 = st.columns(3)
    run_simulation = col1.checkbox("运行仿真", value=True)
    use_real_llm = col2.checkbox("优先使用真实 LLM", value=True)
    llm_mode = col3.selectbox(
        "大模型执行模式",
        ["fast_real", "full_real", "mock"],
        index=0,
        format_func=display_status,
    )
    automatic_horizon = st.checkbox("根据 GlobalSchedulePlan 自动设置仿真时域", value=True)
    simulation_end_time = None
    if not automatic_horizon:
        simulation_end_time = st.number_input("最小仿真结束时间", min_value=0, max_value=10000, value=200, step=10)
    allow_low_quality = st.checkbox("允许仿真低质量方案（仅用于风险验证）", value=False)
    with st.expander("LLM 运行保护", expanded=False):
        llm_timeout = st.number_input("单次 LLM 超时（秒）", min_value=1, max_value=600, value=60)
        llm_max_retry = st.number_input("LLM 最大重试", min_value=0, max_value=10, value=2)
        llm_fallback = st.checkbox("单个智能体失败时使用确定性备用分析", value=True)
    if st.button("测试真实 LLM 连接"):
        with st.spinner("正在发送最小 LLM 测试请求..."):
            smoke = client.llm_smoke_test()
        if not smoke["success"]:
            render_error_box(smoke["error"] or "LLM smoke-test 请求失败。")
        else:
            data = smoke.get("data", {})
            render_llm_connection_result(data)
    if st.button("一键运行 H-MARS", type="primary", disabled=bool(get_active_full_run_id())):
        payload = {
            "data_dir": data_dir,
            "user_goal": user_goal,
            "run_simulation": run_simulation,
            "allow_low_quality_simulation": allow_low_quality,
            "simulation_end_time": int(simulation_end_time) if simulation_end_time is not None else None,
            "use_real_llm_if_available": use_real_llm,
            "llm_execution_mode": llm_mode,
            "llm_timeout_seconds": int(llm_timeout),
            "llm_max_retry": int(llm_max_retry),
            "llm_fallback": llm_fallback,
            "run_async": True,
        }
        with st.spinner("正在创建后台运行任务..."):
            result = client.run_full(payload)
        if result["success"]:
            run_id = result["data"].get("run_id")
            set_active_full_run_id(run_id)
            render_success_box(f"任务已提交：{display_ref(run_id, 'run')}")
        else:
            render_error_box(result["error"] or "完整运行失败。")
    _render_active_run(client)
    result = st.session_state.get("last_full_run_result")
    if result:
        scheduling = extract_best_plan_from_full_run(result)
        simulation = extract_simulation_summary(result)
        metadata = result.get("metadata", {}) if isinstance(result, dict) else {}
        scheduling_metadata = scheduling.get("metadata", {}) if isinstance(scheduling, dict) else {}
        metadata = {**scheduling_metadata, **metadata}
        _render_run_evidence_consistency(result, scheduling, simulation)
        _render_core_summary(scheduling, simulation)
        render_run_quality_alerts(scheduling, simulation)
        source_rows = llm_source_rows(metadata)
        if source_rows:
            st.subheader("智能体 LLM 来源")
            display_rows = []
            for row in source_rows:
                projected_row = {
                    key: value
                    for key, value in row.items()
                    if not key.startswith("_")
                }
                if projected_row.get("智能体"):
                    projected_row["智能体"] = display_agent_name(
                        projected_row["智能体"]
                    )
                display_rows.append(projected_row)
            st.dataframe(pd.DataFrame(display_rows), use_container_width=True)
            render_llm_run_banner(metadata, source_rows)
            if metadata.get("all_agents_using_real_api"):
                st.success("所有智能体均已成功调用真实大模型 API。")
            elif metadata.get("all_agents_failed_real_api"):
                st.error("真实大模型已启用，但所有智能体调用均失败。系统未回退到 Mock，请检查 API、模型、网络或请求格式。")
                st.caption(
                    "失败智能体："
                    + "、".join(
                        display_agent_name(agent)
                        for agent in metadata.get("real_api_failed_agents", [])
                    )
                )
                _render_llm_error_details(source_rows)
            elif metadata.get("real_api_failed_agents"):
                st.warning("真实大模型已启用，部分智能体调用失败。系统已保留失败原因，未回退到 Mock。")
                st.caption(
                    "失败智能体："
                    + "、".join(
                        display_agent_name(agent)
                        for agent in metadata.get("real_api_failed_agents", [])
                    )
                )
                _render_llm_error_details(source_rows)
            elif metadata.get("mock_fallback_agents"):
                st.warning("当前使用 Mock 备用模式。")
            else:
                st.info("尚未读取到完整的智能体 LLM 来源。")
        render_run_summary_cards({"status": result.get("status"), **scheduling})
        if simulation:
            render_simulation_summary_cards(simulation)
        render_plan_view(scheduling)
        _render_optimization_loop(scheduling)
        _render_score_explanation(scheduling)
        _render_judge_explanation(scheduling)
        _render_performance_report(result.get("performance_report", {}))
        render_json_expander("完整运行技术响应", result)


@st.fragment(run_every=2.0)
def _render_active_run(client: HmarsApiClient) -> None:
    """Poll the active run without rerunning the rest of the Streamlit page."""

    run_id = get_active_full_run_id()
    if not run_id:
        return
    response = client.get_run(run_id)
    if not response["success"]:
        render_error_box(
            response["error"]
            or f"无法读取运行状态：{short_id(run_id, 'run')}"
        )
        return
    record = response["data"]
    status = str(record.get("status", "CREATED"))
    progress = int(record.get("progress_percent", 0) or 0)
    st.subheader("后台运行状态")
    st.progress(
        progress / 100.0,
        text=(
            f"{display_status(status)} · "
            f"{project_display_text(record.get('stage_message', ''))}"
        ),
    )
    cols = st.columns(3)
    cols[0].metric("运行编号", short_id(run_id, "run"))
    cols[1].metric("当前阶段", display_status(status))
    cols[2].metric("进度", f"{progress}%")
    _render_performance_report(record.get("performance_report", {}), title="实时性能")
    history = record.get("status_history", [])
    if history:
        with st.expander("阶段历史", expanded=False):
            st.dataframe(
                pd.DataFrame(_status_history_rows(history)),
                use_container_width=True,
                hide_index=True,
            )
    if status == "COMPLETED":
        completed = {
            "run_id": run_id,
            "status": status,
            **(record.get("result_summary", {}) or {}),
            "performance_report": record.get("performance_report", {}),
        }
        set_last_full_run_result(completed)
        set_active_full_run_id(None)
        st.rerun()
    elif status == "FAILED":
        render_error_box(record.get("error") or "后台运行失败。")
        set_active_full_run_id(None)


def _status_history_rows(history: list[object]) -> list[dict[str, object]]:
    """Project async runtime history without mutating the stored records."""

    rows: list[dict[str, object]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        rows.append({
            display_field_name(key): (
                display_status(value)
                if key in {"status", "state"}
                else project_display_text(value)
                if key in {"stage", "stage_message", "message", "reason"}
                else value
            )
            for key, value in item.items()
        })
    return rows


def _render_performance_report(report: dict, title: str = "RunPerformanceReport") -> None:
    """Render aggregate runtime categories returned by the backend."""

    if not isinstance(report, dict) or not report:
        return
    st.subheader(title)
    labels = {
        "total_time": "总耗时",
        "llm_time": "LLM",
        "algorithm_time": "算法",
        "simulation_time": "仿真",
        "optimization_time": "优化循环",
        "replan_time": "重规划",
    }
    cols = st.columns(3)
    for index, (key, label) in enumerate(labels.items()):
        cols[index % 3].metric(label, f"{float(report.get(key, 0.0) or 0.0):.2f}s")


def _quality_value(value: object) -> object:
    if isinstance(value, dict):
        return (
            value.get("quality_level")
            or value.get("status")
            or value.get("result")
            or "-"
        )
    return value or "-"


def _build_run_evidence_summary(
    result: dict,
    scheduling: dict,
    simulation: dict,
) -> dict:
    """Build one run/plan-version chain without reading any latest artifact."""

    manifest = result.get("run_manifest", {}) if isinstance(result, dict) else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    final_acceptance = result.get("final_acceptance", {}) if isinstance(result, dict) else {}
    final_acceptance = final_acceptance if isinstance(final_acceptance, dict) else {}
    judge = scheduling.get("judge_decision", {}) if isinstance(scheduling, dict) else {}
    judge = judge if isinstance(judge, dict) else {}
    baseline = scheduling.get("baseline_plan", {}) if isinstance(scheduling, dict) else {}
    baseline = baseline if isinstance(baseline, dict) else {}
    debate = scheduling.get("a2a_debate", {}) if isinstance(scheduling, dict) else {}
    debate = debate if isinstance(debate, dict) else {}
    planning_quality = scheduling.get("planning_quality", {}) if isinstance(scheduling, dict) else {}
    execution_quality = simulation.get("execution_quality", {}) if isinstance(simulation, dict) else {}

    return {
        "run_id": manifest.get("run_id") or result.get("run_id") or "-",
        "manifest_run_id": manifest.get("run_id") or "-",
        "initial_plan_id": manifest.get("initial_best_plan_id")
        or baseline.get("plan_id")
        or "-",
        "judge_selected_candidate_id": manifest.get("judge_selected_candidate_id")
        or scheduling.get("judge_selected_candidate_id")
        or judge.get("selected_plan_id")
        or "-",
        "optimized_plan_id": manifest.get("adopted_optimized_plan_id")
        or scheduling.get("adopted_optimized_plan_id")
        or scheduling.get("best_plan_id")
        or "-",
        "final_executed_plan_id": manifest.get("simulation_final_plan_id")
        or scheduling.get("final_executed_plan_id")
        or simulation.get("final_plan_id")
        or "-",
        "planning_quality": final_acceptance.get("planning_quality")
        or _quality_value(planning_quality),
        "execution_quality": final_acceptance.get("execution_quality")
        or _quality_value(execution_quality),
        "final_acceptance": final_acceptance.get("final_status") or "-",
        "debate_status": debate.get("status") or "-",
    }


def _render_run_evidence_consistency(
    result: dict,
    scheduling: dict,
    simulation: dict,
) -> None:
    summary = _build_run_evidence_summary(result, scheduling, simulation)
    st.subheader("当前运行证据链")
    if summary["manifest_run_id"] == "-":
        st.warning("当前运行缺失 RunEvidenceManifest；未从其他运行读取证据补齐。")
    elif str(summary["manifest_run_id"]) != str(result.get("run_id") or ""):
        st.error(
            "运行证据绑定不一致：结果 "
            f"{short_id(result.get('run_id'), 'run')}，证据清单 "
            f"{short_id(summary['manifest_run_id'], 'run')}。"
        )
    st.caption(f"运行编号：{short_id(summary['run_id'], 'run')}")
    plan_cols = st.columns(4)
    plan_cols[0].metric("初始方案", short_id(summary["initial_plan_id"], "plan"))
    plan_cols[1].metric(
        "综合裁决候选",
        short_id(summary["judge_selected_candidate_id"], "candidate"),
    )
    plan_cols[2].metric("优化后方案", short_id(summary["optimized_plan_id"], "plan"))
    plan_cols[3].metric(
        "最终执行方案",
        short_id(summary["final_executed_plan_id"], "plan"),
    )
    quality_cols = st.columns(4)
    quality_cols[0].metric("规划质量", _status_label(summary["planning_quality"]))
    quality_cols[1].metric("执行质量", _status_label(summary["execution_quality"]))
    quality_cols[2].metric("最终验收状态", _status_label(summary["final_acceptance"]))
    quality_cols[3].metric("Debate", _status_label(summary["debate_status"]))


def _render_core_summary(scheduling: dict, simulation: dict) -> None:
    """Render the main scheduling and simulation metrics after a run."""

    metrics = scheduling.get("metrics", {}) if isinstance(scheduling, dict) else {}
    judge = scheduling.get("judge_decision", {}) if isinstance(scheduling, dict) else {}
    plan_fields = plan_display_fields(scheduling.get("best_plan_id"))
    cards = {
        "最佳方案名称": plan_fields["方案名称"],
        "调度方案编号": plan_fields["调度方案编号"],
        "最佳策略": display_strategy_name(
            scheduling.get("strategy_name") or scheduling.get("best_plan_id")
        ),
        "综合得分": scheduling.get("best_score", metrics.get("game_total_score", "-")),
        "裁决结果": _status_label(judge.get("decision", "-")) if isinstance(judge, dict) else "-",
        "任务完成率": simulation.get("completion_rate", "-") if isinstance(simulation, dict) else "-",
        "规则违规数": scheduling.get("rule_violation_count", metrics.get("rule_violation_count", 0)),
        "严重违规数": scheduling.get("rule_critical_violation_count", metrics.get("rule_critical_violation_count", 0)),
        "交通冲突数": scheduling.get("traffic_conflict_count", metrics.get("traffic_conflict_count", 0)),
        "低电量机器人": scheduling.get("energy_low_battery_robot_count", metrics.get("energy_low_battery_robot_count", 0)),
        "重规划次数": simulation.get("total_replan_count", 0) if isinstance(simulation, dict) else 0,
    }
    st.subheader("运行核心摘要")
    cols = st.columns(5)
    for index, (label, value) in enumerate(cards.items()):
        cols[index % 5].metric(label, value)


def _render_optimization_loop(scheduling: dict) -> None:
    """Render quality gate and LLM-guided optimization trace."""

    if not isinstance(scheduling, dict):
        return
    gate = scheduling.get("plan_quality_gate") or {}
    initial_gate = scheduling.get("initial_plan_quality_gate") or {}
    trace = scheduling.get("optimization_trace") or {}
    advice = scheduling.get("llm_optimization_advice") or {}
    adjustments = scheduling.get("llm_score_adjustments") or []
    if not any([gate, trace, advice, adjustments]):
        return

    st.subheader("方案优化闭环")
    baseline = scheduling.get("baseline_plan", {}) if isinstance(scheduling.get("baseline_plan"), dict) else {}
    cols = st.columns(4)
    cols[0].metric(
        "初始质量等级",
        display_status(initial_gate.get("quality_level", "-"))
        if isinstance(initial_gate, dict)
        else "-",
    )
    cols[1].metric(
        "最终质量等级",
        display_status(gate.get("quality_level", "-"))
        if isinstance(gate, dict)
        else "-",
    )
    cols[2].metric("LLM 是否影响排序", "是" if trace.get("changed_by_llm_guidance") else "否")
    cols[3].metric("得分变化", trace.get("score_improvement", scheduling.get("score_delta", "-")))
    comparison = st.columns(4)
    comparison[0].metric("初始方案", short_id(baseline.get("plan_id"), "plan"))
    comparison[1].metric("初始得分", baseline.get("score", "-"))
    comparison[2].metric(
        "优化后方案",
        short_id(scheduling.get("best_plan_id"), "plan"),
    )
    comparison[3].metric("优化后得分", scheduling.get("best_score", "-"))

    if gate.get("quality_level") == "rejected":
        st.error("当前方案未通过质量门控。默认不建议直接仿真，除非用于风险验证或人工复核。")
    elif gate.get("quality_level") == "poor":
        st.warning("当前方案质量等级较差。系统已尝试通过大模型优化建议进行受控评分修正和候选方案重排序。")
    elif gate:
        st.success("当前方案已通过质量门控，可进入后续仿真验证。")

    if gate.get("reasons"):
        st.markdown(
            "**质量门控原因：** "
            + "；".join(
                project_display_text(item)
                for item in gate.get("reasons", [])
            )
        )
    if advice:
        st.markdown(
            f"**优化建议来源：** {display_status(advice.get('advisor_source', '-'))}"
        )
        st.markdown(
            f"**优化目标：** "
            f"{project_display_text(advice.get('optimization_goal', '-'))}"
        )
        directive_rows = [
            {
                "优化动作": display_status(item.get("action")),
                "原因": project_display_text(item.get("reason")),
                "预期效果": project_display_text(item.get("expected_effect")),
                "强度": item.get("strength"),
            }
            for item in advice.get("directives", [])
            if isinstance(item, dict)
        ]
        if directive_rows:
            st.dataframe(pd.DataFrame(directive_rows), use_container_width=True, hide_index=True)
    if adjustments:
        with st.expander("查看 LLM 受限评分修正", expanded=False):
            st.dataframe(pd.DataFrame(adjustments), use_container_width=True)
    if trace:
        parameter_rows = []
        for round_item in trace.get("rounds", []):
            for item in round_item.get("accepted_parameter_directives", []):
                parameter_rows.append({"round": round_item.get("round"), "status": "accepted", **item})
            for item in round_item.get("rejected_parameter_directives", []):
                parameter_rows.append({"round": round_item.get("round"), "status": "rejected", **item})
        if parameter_rows:
            st.markdown("**可执行参数指令（白名单校验结果）**")
            display_rows = []
            for item in parameter_rows:
                display_rows.append({
                    "优化轮次": item.get("round"),
                    "校验结果": display_status(item.get("status")),
                    "提出智能体": display_agent_name(item.get("agent")),
                    "参数": display_field_name(
                        item.get("parameter") or item.get("target")
                    ),
                    "操作": display_status(item.get("operation")),
                    "调整值": item.get("value"),
                    "理由": project_display_text(item.get("reason")),
                    "置信度": item.get("confidence"),
                })
            st.dataframe(
                pd.DataFrame(display_rows),
                use_container_width=True,
                hide_index=True,
            )
        with st.expander("优化轨迹 JSON", expanded=False):
            st.json(trace)


def _render_judge_explanation(scheduling: dict) -> None:
    """Render why the plan was selected or needs review."""

    judge = scheduling.get("judge_decision", {}) if isinstance(scheduling, dict) else {}
    if not isinstance(judge, dict) or not judge:
        return
    st.subheader("裁决解释")
    decision = judge.get("decision", "-")
    reason = judge.get("reason", "暂无裁决原因。")
    st.markdown(f"**裁决结果：** {_status_label(decision)}")
    st.markdown(f"**原因：** {project_display_text(reason)}")
    if judge.get("key_risks"):
        st.warning(
            "初始裁决风险（候选阶段）："
            + "；".join(
                project_display_text(item)
                for item in judge.get("key_risks", [])
            )
        )
    if judge.get("recommended_actions"):
        st.info(
            "推荐操作："
            + "；".join(
                project_display_text(item)
                for item in judge.get("recommended_actions", [])
            )
        )


def _render_score_explanation(scheduling: dict) -> None:
    """Explain game scoring components for the selected plan."""

    metrics = scheduling.get("metrics", {}) if isinstance(scheduling, dict) else {}
    breakdown = metrics.get("game_score_breakdown", {}) if isinstance(metrics, dict) else {}
    if not isinstance(breakdown, dict) or not breakdown:
        return
    st.subheader("为什么选择该方案")
    rows = [
        ("订单完成情况", breakdown.get("order_fulfillment_score")),
        ("截止时间满足度", breakdown.get("deadline_satisfaction_score")),
        ("路径效率", breakdown.get("path_efficiency_score")),
        ("交通安全", breakdown.get("traffic_safety_score")),
        ("电量安全", breakdown.get("energy_safety_score")),
        ("充电效率", breakdown.get("charging_efficiency_score")),
        ("负载均衡", breakdown.get("load_balance_score")),
        ("规则合规", breakdown.get("rule_compliance_score")),
        ("最终综合得分", breakdown.get("total_score")),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["维度", "得分"]), use_container_width=True)
    weights = metrics.get("game_scoring_weights", {})
    if weights:
        with st.expander("GameScoring 权重", expanded=False):
            st.json(weights)
