"""Multi-agent collaboration and game-theoretic dashboard component."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.data_adapters import (
    describe_a2a_parse_issue,
    extract_artifact_list,
    parse_a2a_messages,
    parse_a2a_opinions,
)
from hmars.dashboard.layout import render_json_expander
from hmars.dashboard.plan_display import plan_display_fields
from hmars.dashboard.session_state import get_last_full_run_result


AGENT_ORDER = [
    "DispatcherAgent",
    "OrderPriorityAgent",
    "RobotResourceAgent",
    "TrafficSafetyAgent",
    "ChargingResourceAgent",
    "RuleRAGAgent",
    "JudgeAgent",
    "ReportAgent",
]

AGENT_ROLES = {
    "DispatcherAgent": "总调度智能体，负责理解用户目标并组织调度流程。",
    "OrderPriorityAgent": "订单优先级智能体，负责分析紧急订单、易碎品订单、重货订单和等待补偿。",
    "RobotResourceAgent": "机器人资源智能体，负责分析机器人状态、电量、载重和可用性。",
    "TrafficSafetyAgent": "交通安全智能体，负责分析路径冲突、拥堵、窄通道和死锁风险。",
    "ChargingResourceAgent": "充电资源智能体，负责分析电量风险、充电桩占用和机会充电。",
    "RuleRAGAgent": "规则审计智能体，负责基于规则库检查违规风险。",
    "JudgeAgent": "裁决智能体，负责综合多方意见选择最终方案。",
    "ReportAgent": "报告智能体，负责生成调度报告和可解释总结。",
}

AGENT_OBJECTIVES = {
    "DispatcherAgent": "全局调度目标",
    "OrderPriorityAgent": "订单时效与优先级",
    "RobotResourceAgent": "机器人资源可用性",
    "TrafficSafetyAgent": "交通安全与冲突规避",
    "ChargingResourceAgent": "电量安全与充电资源",
    "RuleRAGAgent": "规则合规",
    "JudgeAgent": "多目标权衡裁决",
    "ReportAgent": "结果解释与复盘",
}

POSITION_LABELS = {
    "support": "支持",
    "oppose": "反对",
    "suggest": "建议",
    "decide": "裁决",
    "report": "报告",
    "warning": "风险提醒",
}

SOURCE_LABELS = {
    "real_api": "真实 API",
    "real_api_failed": "真实 API 调用失败",
    "mock_fallback": "Mock 备用模式",
    "not_called": "未调用",
    "unknown": "未知",
    "None": "未知",
}


def render_agent_view(client: HmarsApiClient) -> None:
    """Render multi-agent collaboration, game conflicts, and LLM status."""

    st.markdown(
        "展示 8 个 LangGraph 智能体围绕同一次仓储调度任务形成的协作意见、"
        "目标冲突、资源博弈和最终裁决依据。"
    )

    opinions_content, opinion_source = _current_run_artifact(client, "a2a_opinions_path", "a2a_opinions")
    messages_content, message_source = _current_run_artifact(client, "a2a_messages_path", "a2a_messages")
    opinions = parse_a2a_opinions(opinions_content or {})
    messages = parse_a2a_messages(messages_content or {})
    parse_issue = describe_a2a_parse_issue(opinions_content or {})

    if not opinions:
        st.warning(
            "已尝试读取 A2A opinions，但未解析到可展示意见。"
            "系统将基于本次 Agent 输出生成兜底 opinions，并明确标记来源。"
        )
        st.json(
            {
                "当前 run_id": _current_run_id(),
                "opinions 查找结果": opinion_source,
                "messages 查找结果": message_source,
                "解析诊断": parse_issue,
            }
        )
        opinions = _derive_fallback_opinions()

    opinions = _ensure_eight_opinions(opinions)
    messages = messages or _derive_fallback_messages(opinions)
    judge = _judge_decision()
    scheduling = _scheduling_summary()

    _render_flow_overview(opinions)
    _render_opinion_table(opinions)
    _render_collaboration_chain(messages)
    _render_debate_rounds(scheduling)
    _render_game_matrix(judge)
    _render_judge_panel(opinions, judge, scheduling)
    _render_optimization_advisor_panel(scheduling)
    _render_llm_status(opinions)

    with st.expander("A2A artifact 读取信息", expanded=False):
        st.json(
            {
                "opinions_source": opinion_source,
                "messages_source": message_source,
                "opinion_count": len(opinions),
                "message_count": len(messages),
                "parse_issue": parse_issue,
            }
        )


def _latest_matching(client: HmarsApiClient, token: str) -> tuple[dict[str, Any] | None, str]:
    response = client.list_artifacts("traces", limit=100)
    if not response["success"]:
        return None, f"无法列出 outputs/agent_traces: {response.get('error')}"
    artifacts = [item for item in extract_artifact_list(response) if token in item.get("filename", "")]
    if not artifacts:
        return None, f"outputs/agent_traces 中未找到包含 {token} 的文件"
    content = client.get_artifact("traces", artifacts[0]["filename"])
    if not content["success"]:
        return None, f"读取 {artifacts[0]['filename']} 失败: {content.get('error')}"
    return content, f"latest:{artifacts[0]['filename']}"


def _current_run_artifact(client: HmarsApiClient, key: str, token: str) -> tuple[dict[str, Any] | None, str]:
    result = get_last_full_run_result() or {}
    artifacts = result.get("artifacts", {}) if isinstance(result, dict) else {}
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    metadata = scheduling.get("metadata", {}) if isinstance(scheduling, dict) else {}
    path = artifacts.get(key) or metadata.get(key)
    if path:
        filename = Path(str(path)).name
        content = client.get_artifact("traces", filename)
        if content["success"]:
            return content, f"current_run:{filename}"
        return None, f"current_run:{filename} 读取失败: {content.get('error')}"
    return _latest_matching(client, token)


def _render_flow_overview(opinions: list[dict[str, Any]]) -> None:
    st.subheader("1. 多智能体流程总览")
    opinions_by_agent = {item.get("agent_name"): item for item in opinions}
    rows = []
    for agent in AGENT_ORDER:
        opinion = opinions_by_agent.get(agent, {})
        metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
        rows.append(
            {
                "智能体名称": agent,
                "中文职责": AGENT_ROLES[agent],
                "LLM 状态": _source_label(metadata.get("llm_source")),
                "是否产出意见": "是" if opinion else "否",
                "是否参与裁决": "是" if agent != "ReportAgent" else "否，负责报告复盘",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("流程链：" + " -> ".join(AGENT_ORDER))


def _render_opinion_table(opinions: list[dict[str, Any]]) -> None:
    st.subheader("2. 多智能体协作意见表")
    rows = []
    for opinion in opinions:
        metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
        agent = opinion.get("agent_name", "-")
        rows.append(
            {
                "智能体": agent,
                "角色": AGENT_ROLES.get(agent, "-"),
                "关注目标": AGENT_OBJECTIVES.get(agent, opinion.get("objective", "-")),
                "立场": _position_label(opinion.get("position")),
                "意见摘要": opinion.get("reason", "-"),
                "证据来源": _evidence_summary(opinion),
                "置信度": opinion.get("confidence", "-"),
                "LLM 来源": _source_label(metadata.get("llm_source")),
                "调用状态": "成功" if metadata.get("llm_success") else "失败或兜底",
                "影响的方案 ID": opinion.get("plan_id") or "-",
                "opinion_source": metadata.get("opinion_source", "real_agent_output"),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_collaboration_chain(messages: list[dict[str, Any]]) -> None:
    st.subheader("3. 合作链路展示")
    chain_rows = [
        ("DispatcherAgent", "向所有 Agent 分发用户目标和调度上下文。"),
        ("OrderPriorityAgent", "向 JudgeAgent 提供订单优先级证据。"),
        ("RobotResourceAgent", "向 JudgeAgent 提供机器人资源可用性证据。"),
        ("TrafficSafetyAgent", "向 JudgeAgent 提供交通冲突和拥堵风险证据。"),
        ("ChargingResourceAgent", "向 JudgeAgent 提供电量和充电风险证据。"),
        ("RuleRAGAgent", "向 JudgeAgent 提供规则合规证据。"),
        ("JudgeAgent", "综合所有证据，形成最终方案裁决。"),
        ("ReportAgent", "接收裁决结果，生成可解释报告。"),
    ]
    st.dataframe(pd.DataFrame(chain_rows, columns=["智能体", "协作信息流"]), use_container_width=True, hide_index=True)

    message_rows = []
    for message in messages:
        payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
        content = message.get("content", {}) if isinstance(message.get("content"), dict) else {}
        sender = message.get("from_agent") or message.get("sender_agent")
        receiver = message.get("to_agent") or message.get("receiver_agent")
        message_rows.append(
            {
                "sender -> receiver": f"{sender} -> {receiver}",
                "message_type": message.get("message_type"),
                "intent": message.get("intent"),
                "summary": payload.get("reason") or content.get("summary") or str(content or payload)[:160],
                "round_id": payload.get("round_id", (message.get("metadata") or {}).get("round_id")),
                "plan_version": payload.get("plan_version"),
                "candidate_id": payload.get("candidate_id"),
                "position": payload.get("position"),
                "utility_change": payload.get("utility_change"),
            }
        )
    if message_rows:
        with st.expander("查看 A2A 消息流", expanded=False):
            st.dataframe(pd.DataFrame(message_rows), use_container_width=True, hide_index=True)


def _render_debate_rounds(scheduling: dict[str, Any]) -> None:
    """Render real analysis, challenge, compromise, and Judge evidence."""

    debate = scheduling.get("a2a_debate", {}) if isinstance(scheduling, dict) else {}
    if not isinstance(debate, dict) or not debate:
        return
    st.subheader("4. 真实 A2A Debate 轮次")
    cols = st.columns(4)
    cols[0].metric("Debate 轮数", debate.get("round_count", 0))
    cols[1].metric("冲突意见数", debate.get("conflict_count", 0))
    cols[2].metric("折中候选", debate.get("recommended_candidate_id", "-"))
    cols[3].metric("状态", debate.get("status", "-"))
    rows = []
    for message in debate.get("messages", []):
        payload = message.get("payload", {}) if isinstance(message, dict) else {}
        rows.append(
            {
                "round": payload.get("round_id"),
                "from": message.get("from_agent"),
                "to": message.get("to_agent"),
                "position": payload.get("position"),
                "candidate": payload.get("candidate_id"),
                "argument": payload.get("argument") or payload.get("reason"),
                "confidence": message.get("confidence"),
                "utility_change": payload.get("utility_change"),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("round"), use_container_width=True, hide_index=True)
    utility = debate.get("utility_change_by_candidate", {})
    if utility:
        utility_frame = pd.DataFrame(
            {"candidate": list(utility), "utility_change": list(utility.values())}
        ).set_index("candidate")
        st.bar_chart(utility_frame)


def _render_game_matrix(judge: dict[str, Any]) -> None:
    st.subheader("4. 博弈冲突矩阵")
    decision = judge.get("decision", "manual_review") if isinstance(judge, dict) else "manual_review"
    reason = (
        judge.get("reason", "基于现有规则、交通、电量和订单目标综合权衡。")
        if isinstance(judge, dict)
        else "-"
    )
    rows = [
        {
            "博弈主题": "订单效率 vs 交通安全",
            "参与智能体": "OrderPriorityAgent / TrafficSafetyAgent",
            "冲突描述": "紧急订单希望优先完成，但交通安全可能反对高拥堵或窄通道路径。",
            "风险等级": "高" if decision == "manual_review" else "中",
            "JudgeAgent 裁决结果": decision,
            "裁决理由": reason,
        },
        {
            "博弈主题": "订单效率 vs 电量安全",
            "参与智能体": "OrderPriorityAgent / ChargingResourceAgent",
            "冲突描述": "紧急任务追求时效，低电量机器人执行远距离任务会增加失败风险。",
            "风险等级": "中",
            "JudgeAgent 裁决结果": decision,
            "裁决理由": reason,
        },
        {
            "博弈主题": "路径最短 vs 规则合规",
            "参与智能体": "TrafficSafetyAgent / RuleRAGAgent",
            "冲突描述": "短路径可能穿过窄通道、拥堵区域或触发规则违规。",
            "风险等级": "高",
            "JudgeAgent 裁决结果": decision,
            "裁决理由": reason,
        },
        {
            "博弈主题": "负载均衡 vs 最快完成",
            "参与智能体": "RobotResourceAgent / OrderPriorityAgent",
            "冲突描述": "最近最快机器人可能承担过多任务，机器人资源智能体会关注负载均衡。",
            "风险等级": "中",
            "JudgeAgent 裁决结果": decision,
            "裁决理由": reason,
        },
        {
            "博弈主题": "充电资源占用 vs 当前任务完成",
            "参与智能体": "ChargingResourceAgent / DispatcherAgent / JudgeAgent",
            "冲突描述": "低电量机器人需要充电，但任务执行可能要求暂缓充电或重新分配。",
            "风险等级": "中",
            "JudgeAgent 裁决结果": decision,
            "裁决理由": reason,
        },
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_judge_panel(opinions: list[dict[str, Any]], judge: dict[str, Any], scheduling: dict[str, Any]) -> None:
    st.subheader("5. JudgeAgent 裁决面板")
    metrics = scheduling.get("metrics", {}) if isinstance(scheduling, dict) else {}
    selected_plan_id = judge.get("selected_plan_id") or scheduling.get("best_plan_id") or "-"
    plan_fields = plan_display_fields(selected_plan_id)
    supporting = [item.get("agent_name") for item in opinions if item.get("position") in {"support", "decide", "report"}]
    risky = [
        item.get("agent_name")
        for item in opinions
        if item.get("position") in {"oppose", "suggest", "warning"} or item.get("risks")
    ]
    cols = st.columns(4)
    cols[0].metric("最终方案名称", plan_fields["方案名称"])
    cols[1].metric("综合得分", scheduling.get("best_score") or metrics.get("game_total_score", "-"))
    cols[2].metric("裁决结果", judge.get("decision", "-"))
    cols[3].metric("是否需要人工复核", "是" if judge.get("decision") == "manual_review" else "否")
    st.caption(f"方案编号：{plan_fields['方案编号']}")
    st.write(f"支持该方案的 Agent：{', '.join(filter(None, supporting)) or '-'}")
    st.write(f"反对或提醒风险的 Agent：{', '.join(filter(None, risky)) or '-'}")
    st.write(
        "关键裁决依据："
        + str(judge.get("reason", "暂无裁决原因，使用现有调度指标生成 fallback 裁决摘要。"))
    )
    if judge.get("key_risks"):
        st.warning("保留风险点：" + "；".join(str(item) for item in judge.get("key_risks", [])))
    st.info(
        "为什么没有选择其他候选方案：当前页面基于 best_plan、GameScoring、规则风险、交通风险和电量风险展示裁决依据；"
        "若候选方案明细不足，则以最终 best_plan 的综合评分和风险指标作为 fallback 说明。"
    )
    render_json_expander("JudgeAgent 原始裁决 JSON", judge)


def _render_optimization_advisor_panel(scheduling: dict[str, Any]) -> None:
    st.subheader("6. LLMOptimizationAdvisor 优化建议")
    advice = scheduling.get("llm_optimization_advice", {}) if isinstance(scheduling, dict) else {}
    trace = scheduling.get("optimization_trace", {}) if isinstance(scheduling, dict) else {}
    adjustments = scheduling.get("llm_score_adjustments", []) if isinstance(scheduling, dict) else []
    gate = scheduling.get("plan_quality_gate", {}) if isinstance(scheduling, dict) else {}
    if not any([advice, trace, adjustments, gate]):
        st.info("本次运行尚未读取到优化闭环 artifact。系统仍可展示多智能体协作与裁决过程。")
        return
    cols = st.columns(4)
    cols[0].metric("质量等级", gate.get("quality_level", "-") if isinstance(gate, dict) else "-")
    cols[1].metric("建议来源", advice.get("advisor_source", "-") if isinstance(advice, dict) else "-")
    cols[2].metric("是否影响排序", "是" if trace.get("changed_by_llm_guidance") else "否")
    cols[3].metric("得分提升", trace.get("score_improvement", "-"))
    if isinstance(advice, dict) and advice.get("explanation"):
        st.markdown(advice["explanation"])
    directive_rows = [
        {
            "优化动作": item.get("action"),
            "原因": item.get("reason"),
            "预期效果": item.get("expected_effect"),
            "强度": item.get("strength"),
        }
        for item in advice.get("directives", [])
        if isinstance(item, dict)
    ] if isinstance(advice, dict) else []
    if directive_rows:
        st.dataframe(pd.DataFrame(directive_rows), use_container_width=True, hide_index=True)
    if adjustments:
        with st.expander("受限评分修正明细", expanded=False):
            st.dataframe(pd.DataFrame(adjustments), use_container_width=True)
    st.caption("边界说明：大模型只提出优化指令和受限评分修正，最终方案仍来自 MRTA、MAPF、Traffic、Charging、RuleRAG、GameScoring 校验后的候选方案。")


def _render_llm_status(opinions: list[dict[str, Any]]) -> None:
    st.subheader("7. LLM 调用状态与可信度说明")
    rows = []
    failed = []
    fallback = []
    mock_agents = []
    for opinion in opinions:
        metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
        agent = opinion.get("agent_name", "-")
        source = str(metadata.get("llm_source", "unknown"))
        success = bool(metadata.get("llm_success"))
        if source == "real_api_failed":
            failed.append(agent)
        if source == "mock_fallback":
            mock_agents.append(agent)
        if metadata.get("fallback_type"):
            fallback.append(agent)
        rows.append(
            {
                "智能体": agent,
                "LLM 来源": _source_label(source),
                "调用状态": "成功" if success else "失败或兜底",
                "模型名称": metadata.get("llm_model", "-"),
                "是否回退": "是" if source == "mock_fallback" else "否",
                "算法兜底": metadata.get("fallback_type", "-"),
                "错误原因": _short_error(metadata.get("llm_error")),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if failed:
        st.warning(
            "真实大模型已启用，部分智能体调用失败。系统保留失败原因，并基于传统算法结果生成兜底意见，未回退到 Mock。"
        )
        st.caption(f"失败智能体：{failed}")
    elif rows and all(row["LLM 来源"] == "真实 API" and row["调用状态"] == "成功" for row in rows):
        st.success("所有智能体均已成功调用真实大模型 API。")
    if mock_agents:
        st.warning(f"当前存在 Mock 备用模式智能体：{mock_agents}")
    if fallback:
        st.info(f"使用算法兜底意见的智能体：{fallback}")


def _derive_fallback_opinions() -> list[dict[str, Any]]:
    result = get_last_full_run_result() or {}
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    metadata = result.get("metadata", {}) if isinstance(result, dict) else {}
    sched_meta = scheduling.get("metadata", {}) if isinstance(scheduling, dict) else {}
    merged_meta = {**sched_meta, **metadata}
    sources = merged_meta.get("agent_llm_sources", {}) if isinstance(merged_meta.get("agent_llm_sources"), dict) else {}
    judge = scheduling.get("judge_decision", {}) if isinstance(scheduling, dict) else {}
    plan_id = scheduling.get("best_plan_id") or judge.get("selected_plan_id") or "-"
    opinions = []
    for agent in AGENT_ORDER:
        source = sources.get(agent, "not_called")
        opinions.append(
            {
                "agent_name": agent,
                "role": agent,
                "plan_id": plan_id,
                "position": "decide" if agent == "JudgeAgent" else "report" if agent == "ReportAgent" else "suggest",
                "objective": AGENT_OBJECTIVES[agent],
                "reason": _fallback_reason(agent, judge),
                "recommendation": judge.get("decision", "manual_review") if agent == "JudgeAgent" else "review_evidence",
                "confidence": 0.6,
                "evidence": {"source": "derived_from_agent_output"},
                "risks": judge.get("key_risks", []) if agent == "JudgeAgent" else [],
                "metadata": {
                    "opinion_source": "derived_from_agent_output",
                    "llm_source": source,
                    "llm_success": source == "real_api",
                    "llm_model": merged_meta.get("llm_model"),
                    "fallback_type": "derived_agent_output",
                },
            }
        )
    return opinions


def _ensure_eight_opinions(opinions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_agent = {item.get("agent_name"): item for item in opinions if isinstance(item, dict)}
    fallback = {item.get("agent_name"): item for item in _derive_fallback_opinions()}
    return [by_agent.get(agent) or fallback[agent] for agent in AGENT_ORDER]


def _derive_fallback_messages(opinions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages = []
    for opinion in opinions:
        agent = opinion.get("agent_name")
        receiver = "ReportAgent" if agent == "JudgeAgent" else "JudgeAgent"
        messages.append(
            {
                "from_agent": agent,
                "to_agent": receiver,
                "message_type": "derived_opinion",
                "intent": opinion.get("objective"),
                "payload": {"reason": opinion.get("reason")},
                "metadata": {"message_source": "derived_from_agent_output"},
            }
        )
    return messages


def _fallback_reason(agent: str, judge: dict[str, Any]) -> str:
    if agent == "JudgeAgent":
        return judge.get("reason", "基于现有多智能体证据进行综合裁决。")
    if agent == "ReportAgent":
        return "根据裁决结果生成调度报告和复盘摘要。"
    return f"{AGENT_ROLES[agent]} 当前意见由已有算法输出和 LLM metadata 派生。"


def _current_run_id() -> str | None:
    result = get_last_full_run_result() or {}
    return result.get("run_id") if isinstance(result, dict) else None


def _scheduling_summary() -> dict[str, Any]:
    result = get_last_full_run_result() or {}
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    return scheduling if isinstance(scheduling, dict) else {}


def _judge_decision() -> dict[str, Any]:
    scheduling = _scheduling_summary()
    judge = scheduling.get("judge_decision", {}) if isinstance(scheduling, dict) else {}
    return judge if isinstance(judge, dict) else {}


def _position_label(position: object) -> str:
    return POSITION_LABELS.get(str(position), str(position or "-"))


def _source_label(source: object) -> str:
    return SOURCE_LABELS.get(str(source), str(source or "未知"))


def _short_error(error: object, limit: int = 120) -> str:
    if not error:
        return ""
    text = str(error)
    return text if len(text) <= limit else text[:limit] + "..."


def _evidence_summary(opinion: dict[str, Any]) -> str:
    metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
    evidence = opinion.get("evidence", {})
    if metadata.get("opinion_source"):
        return str(metadata["opinion_source"])
    if isinstance(evidence, dict) and evidence:
        return ", ".join(list(evidence.keys())[:4])
    if isinstance(evidence, list) and evidence:
        return f"{len(evidence)} 条证据"
    return "A2A opinion"
