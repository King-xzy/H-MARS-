"""Multi-agent collaboration and game-theoretic dashboard component."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from hmars.dashboard.api_client import HmarsApiClient
from hmars.dashboard.data_adapters import (
    describe_a2a_parse_issue,
    parse_a2a_messages,
    parse_a2a_opinions,
    parse_schedule_artifact,
)
from hmars.dashboard.layout import render_json_expander
from hmars.dashboard.plan_display import plan_display_fields
from hmars.dashboard.session_state import (
    get_last_full_run_result,
    get_selected_evidence_run_id,
    set_selected_evidence_run_id,
)
from hmars.presentation.display_labels import (
    display_agent_name,
    display_field_name,
    display_ref,
    display_status,
    project_display_text,
    short_id,
)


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

DECISION_EXPLANATIONS = {
    "manual_review": "仍有未消解风险或质量门未通过，需要人工复核后才能执行。",
    "acceptable": "已达到可接受阈值，但仍保留需要关注的风险或优化空间。",
    "approved": "裁决记录表明方案已通过当前审批条件。",
    "approved_with_warnings": "方案已获批准，但最终执行证据仍保留低风险告警。",
    "approve": "裁决记录表明方案已通过当前审批条件。",
    "approve_with_conditions": "方案可继续进入优化或验证，但必须满足裁决中列出的附加条件。",
}

STATUS_LABELS = {
    "manual_review": "需要人工复核",
    "approved": "已批准执行",
    "approved_with_warnings": "已批准，保留风险提示",
    "rejected": "已拒绝",
    "judge_resolved": "裁决已完成",
}

CONTRIBUTION_STATUS_LABELS = {
    "direct_verified": "直接验证",
    "joint_verified": "联合验证",
    "proposed_not_adopted": "已提出但未采纳",
    "rejected_by_validator": "被参数验证器拒绝",
    "adopted_no_observed_gain": "已采纳但未观测到收益",
}

CONFLICT_OBJECTIVES = {
    "DispatcherAgent": "全局调度",
    "OrderPriorityAgent": "订单效率",
    "RobotResourceAgent": "负载均衡",
    "TrafficSafetyAgent": "交通安全",
    "ChargingResourceAgent": "电量与充电安全",
    "RuleRAGAgent": "规则合规",
    "JudgeAgent": "多目标裁决",
    "ReportAgent": "结果解释",
}


def render_agent_view(client: HmarsApiClient) -> None:
    """Render multi-agent collaboration, game conflicts, and LLM status."""

    st.markdown(
        "展示 8 个 LangGraph 智能体围绕同一次仓储调度任务形成的协作意见、"
        "目标冲突、资源博弈和最终裁决依据。"
    )

    run_id = _render_run_selector()
    if not run_id:
        st.warning("尚未选定运行。请先完成一次运行，或明确输入历史运行原始标识。")
        return
    manifest, manifest_error = _load_run_manifest(client, run_id)
    if manifest_error:
        st.warning(manifest_error)
        return
    if str(manifest.get("run_id") or "") != run_id:
        st.error(
            "运行证据绑定不一致："
            f"请求 {short_id(run_id, 'run')}，返回 "
            f"{short_id(manifest.get('run_id'), 'run')}。"
        )
        return

    opinions_content, opinion_source = _current_run_artifact(
        client,
        run_id,
        manifest,
        "a2a_opinions_artifact",
    )
    messages_content, message_source = _current_run_artifact(
        client,
        run_id,
        manifest,
        "a2a_messages_artifact",
    )
    opinions = parse_a2a_opinions(opinions_content or {})
    messages = parse_a2a_messages(messages_content or {})
    parse_issue = describe_a2a_parse_issue(opinions_content or {})

    if not opinions:
        st.warning(
            "当前运行缺失可解析的多智能体评价意见；未使用其他运行的最新证据，"
            "也未生成推测性兜底意见。"
        )
        st.json(
            {
                "当前运行编号": short_id(run_id, "run"),
                "opinions 查找结果": opinion_source,
                "messages 查找结果": message_source,
                "解析诊断": parse_issue,
            }
        )
    if not messages:
        st.warning("当前运行缺失可解析的多智能体协商消息；未回退到其他运行。")

    final_acceptance, acceptance_source = _manifest_json_artifact(
        client,
        run_id,
        manifest,
        "final_acceptance_artifact",
    )
    if not final_acceptance:
        st.warning(
            "当前运行缺失最终验收证据；质量状态显示为“-”，"
            "未从其他运行补齐。"
        )
    scheduling = _scheduling_summary(run_id, manifest, messages)
    judge = _judge_decision(scheduling, messages, manifest)
    debate_messages = _debate_messages(scheduling, messages)
    simulation = _simulation_summary(run_id, manifest)

    _render_evidence_consistency(manifest, scheduling, final_acceptance)
    _render_candidate_ranking(scheduling, opinions, debate_messages)
    _render_flow_overview(opinions)
    _render_opinion_table(opinions)
    _render_collaboration_chain(messages)
    _render_debate_rounds(scheduling, debate_messages, judge)
    _render_game_matrix(debate_messages, judge)
    _render_judge_panel(opinions, judge, scheduling)
    _render_optimization_trajectory(scheduling, simulation)
    _render_optimization_advisor_panel(scheduling)
    _render_contribution_evidence(scheduling)
    _render_llm_status(opinions)

    with st.expander("多智能体证据技术追溯信息", expanded=False):
        st.json(
            {
                "opinions_source": opinion_source,
                "messages_source": message_source,
                "opinion_count": len(opinions),
                "message_count": len(messages),
                "parse_issue": parse_issue,
                "final_acceptance_source": acceptance_source,
            }
        )


def _manifest_from_response(response: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(response, dict) or response.get("success") is False:
        return {}
    data = response.get("data", response)
    return data if isinstance(data, dict) else {}


def _load_run_manifest(
    client: HmarsApiClient,
    run_id: str,
) -> tuple[dict[str, Any], str | None]:
    response = client.get_run_manifest(run_id)
    manifest = _manifest_from_response(response)
    if manifest:
        return manifest, None
    return {}, response.get("error") or f"当前运行缺失 run_manifest：{run_id}"


def _current_run_artifact(
    client: HmarsApiClient,
    run_id: str,
    manifest: dict[str, Any],
    key: str,
) -> tuple[dict[str, Any] | None, str]:
    path = manifest.get(key) if isinstance(manifest, dict) else None
    if not path:
        return None, f"current_run:{run_id} 的 manifest 未登记 {key}；未回退到 latest artifact"
    content = client.get_run_artifact(run_id, str(path))
    if content.get("success"):
        return content, f"manifest:{run_id}:{path}"
    return None, f"manifest:{run_id}:{path} 读取失败: {content.get('error')}"


def _manifest_json_artifact(
    client: HmarsApiClient,
    run_id: str,
    manifest: dict[str, Any],
    key: str,
) -> tuple[dict[str, Any], str]:
    content, source = _current_run_artifact(client, run_id, manifest, key)
    if not content:
        return {}, source
    parsed = parse_schedule_artifact(content)
    return (parsed if isinstance(parsed, dict) else {}), source


def _selected_run_id() -> str | None:
    selected = get_selected_evidence_run_id()
    if selected:
        return str(selected)
    result = get_last_full_run_result() or {}
    run_id = result.get("run_id") if isinstance(result, dict) else None
    return str(run_id) if run_id else None


def _render_run_selector() -> str | None:
    run_id = _selected_run_id()
    with st.expander("按运行编号查看历史协作证据", expanded=run_id is None):
        historical_run_id = st.text_input(
            "历史运行原始标识",
            value="",
            placeholder="必须明确输入；不会自动读取其他运行的最新证据",
            key="agents_explicit_historical_run_id",
        )
        if st.button("读取该次运行的智能体证据", key="agents_select_historical_run"):
            requested = historical_run_id.strip()
            if requested:
                set_selected_evidence_run_id(requested)
                run_id = requested
            else:
                st.warning("请输入明确的历史运行原始标识。")
    return run_id


def _section(scheduling: dict[str, Any], key: str) -> Any:
    """Return a scheduling section, with metadata used only as a compatibility fallback."""

    if not isinstance(scheduling, dict):
        return {}
    direct = scheduling.get(key)
    if direct not in (None, {}, []):
        return direct
    metadata = scheduling.get("metadata", {})
    return metadata.get(key, {}) if isinstance(metadata, dict) else {}


def _debate_messages(
    scheduling: dict[str, Any],
    artifact_messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prefer the round-aware Debate messages embedded in the current scheduling result."""

    debate = _section(scheduling, "a2a_debate")
    embedded = debate.get("messages", []) if isinstance(debate, dict) else []
    if isinstance(embedded, list) and embedded:
        return [item for item in embedded if isinstance(item, dict)]
    return [item for item in artifact_messages if isinstance(item, dict)]


def _candidate_sources(scheduling: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge optional GameScoring records before overlaying Judge evaluations."""

    by_plan: dict[str, dict[str, Any]] = {}
    game = _section(scheduling, "game_scoring_result")
    if not isinstance(game, dict):
        game = _section(scheduling, "game_scoring")
    if isinstance(game, dict):
        for collection in ("scored_plans", "scores"):
            for item in game.get(collection, []):
                if not isinstance(item, dict) or not item.get("plan_id"):
                    continue
                plan_id = str(item["plan_id"])
                by_plan.setdefault(plan_id, {}).update(item)
        comparison = game.get("comparison", {})
        ranked = comparison.get("ranked_plans", []) if isinstance(comparison, dict) else []
        for item in ranked:
            if not isinstance(item, dict) or not item.get("plan_id"):
                continue
            plan_id = str(item["plan_id"])
            by_plan.setdefault(plan_id, {}).update(item)
        for item in game.get("hard_constraint_results", []):
            if not isinstance(item, dict) or not item.get("plan_id"):
                continue
            plan_id = str(item["plan_id"])
            by_plan.setdefault(plan_id, {}).update(
                {
                    "feasible": item.get("feasible"),
                    "hard_violations": item.get("hard_violations", []),
                }
            )

    judge = _section(scheduling, "judge_decision")
    evaluations = judge.get("candidate_evaluations", []) if isinstance(judge, dict) else []
    if not evaluations:
        evaluations = scheduling.get("candidate_evaluations", []) if isinstance(scheduling, dict) else []
    for item in evaluations:
        if not isinstance(item, dict) or not item.get("plan_id"):
            continue
        plan_id = str(item["plan_id"])
        merged = by_plan.setdefault(plan_id, {})
        metrics = merged.get("metrics", {})
        evidence = merged.get("evidence", {})
        merged.update(item)
        if metrics and not merged.get("metrics"):
            merged["metrics"] = metrics
        if evidence and not merged.get("evidence"):
            merged["evidence"] = evidence
    return list(by_plan.values())


def _candidate_stances(
    opinions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> dict[str, dict[str, set[str]]]:
    """Count unique agents with explicit support/oppose positions for each candidate."""

    stances: dict[str, dict[str, set[str]]] = {}

    def collect(agent: object, candidate: object, position: object) -> None:
        if not agent or not candidate or str(position) not in {"support", "oppose"}:
            return
        bucket = stances.setdefault(str(candidate), {"support": set(), "oppose": set()})
        bucket[str(position)].add(str(agent))

    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        collect(
            opinion.get("agent_name"),
            opinion.get("candidate_id") or opinion.get("plan_id"),
            opinion.get("position"),
        )
    for message in messages:
        if not isinstance(message, dict):
            continue
        payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
        metadata = message.get("metadata", {}) if isinstance(message.get("metadata"), dict) else {}
        collect(
            message.get("from_agent") or message.get("sender_agent"),
            payload.get("candidate_id")
            or payload.get("plan_id")
            or metadata.get("candidate_id"),
            payload.get("position") or message.get("position"),
        )
    return stances


def _nested_value(item: dict[str, Any], key: str) -> Any:
    if key in item and item.get(key) is not None:
        return item.get(key)
    for container_key in ("metrics", "evidence"):
        container = item.get(container_key, {})
        if isinstance(container, dict) and container.get(key) is not None:
            return container.get(key)
    return None


def _score_value(item: dict[str, Any], keys: tuple[str, ...]) -> float | str:
    for key in keys:
        value = _nested_value(item, key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return round(float(value), 4)
    return "-"


def _build_candidate_ranking_rows(
    scheduling: dict[str, Any],
    opinions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build candidate ranking rows without substituting missing metrics."""

    judge = _section(scheduling, "judge_decision")
    selected_plan_id = judge.get("selected_plan_id") if isinstance(judge, dict) else None
    stances = _candidate_stances(opinions, messages)
    candidates = _candidate_sources(scheduling)

    def ranking_key(item: dict[str, Any]) -> float:
        value = _score_value(
            item,
            ("canonical_score", "initial_score", "base_score", "objective_score", "total_score"),
        )
        return float(value) if isinstance(value, (int, float)) else float("-inf")

    rows: list[dict[str, Any]] = []
    for rank, item in enumerate(sorted(candidates, key=ranking_key, reverse=True), start=1):
        plan_id = str(item.get("plan_id") or "-")
        feasible = _nested_value(item, "feasible")
        if feasible is None:
            feasible = _nested_value(item, "hard_constraint_feasible")
        candidate_stance = stances.get(plan_id, {"support": set(), "oppose": set()})
        rows.append(
            {
                "排名": rank,
                "plan_id": plan_id,
                "中文名称": plan_display_fields(plan_id)["方案名称"],
                "初始得分": _score_value(
                    item,
                    ("initial_score", "base_score", "objective_score", "total_score"),
                ),
                "canonical score": _score_value(item, ("canonical_score",)),
                "硬约束状态": (
                    "通过" if feasible is True else "未通过" if feasible is False else "-"
                ),
                "支持数": len(candidate_stance["support"]),
                "反对数": len(candidate_stance["oppose"]),
                "Judge 选中": (
                    "是" if selected_plan_id and plan_id == str(selected_plan_id) else "否"
                    if selected_plan_id
                    else "-"
                ),
            }
        )
    return rows


def _render_candidate_ranking(
    scheduling: dict[str, Any],
    opinions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> None:
    st.subheader("候选方案排名与裁决")
    rows = _build_candidate_ranking_rows(scheduling, opinions, messages)
    if not rows:
        st.info("本次运行未提供结构化候选评价证据，候选排名暂不可用。")
        return
    frame = pd.DataFrame(rows)
    for column in ("初始得分", "canonical score"):
        frame[column] = frame[column].map(str)
    frame["候选方案编号"] = frame["plan_id"].map(
        lambda value: short_id(value, "candidate")
    )
    frame = frame.rename(columns={"canonical score": "统一口径综合得分"})
    frame = frame[
        [
            "排名",
            "候选方案编号",
            "中文名称",
            "初始得分",
            "统一口径综合得分",
            "硬约束状态",
            "支持数",
            "反对数",
            "Judge 选中",
        ]
    ]
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption(
        "初始得分、统一口径综合得分与硬约束状态只展示运行证据中的真实字段；"
        "支持数/反对数仅统计明确支持或反对的不同智能体，条件性建议不计为支持。"
    )


def _message_round(message: dict[str, Any]) -> int | None:
    payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
    metadata = message.get("metadata", {}) if isinstance(message.get("metadata"), dict) else {}
    value = payload.get("round_id", metadata.get("round_id"))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _explicit_conflict_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    explicit = []
    for message in messages:
        payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
        position = payload.get("position") or message.get("position")
        if position in {"oppose", "warning"}:
            explicit.append(message)
    round_one = [item for item in explicit if _message_round(item) == 1]
    return round_one or explicit


def _conflict_theme(sender: object, receiver: object) -> str:
    sender_name = str(sender or "")
    receiver_name = str(receiver or "")
    sender_objective = CONFLICT_OBJECTIVES.get(sender_name, sender_name or "未知目标")
    receiver_objective = CONFLICT_OBJECTIVES.get(receiver_name, receiver_name or "未知目标")
    return f"{sender_objective} vs {receiver_objective}"


def _cluster_conflict_topics(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster only explicit Debate conflicts, preserving their real message evidence."""

    clusters: dict[str, dict[str, Any]] = {}
    for message in _explicit_conflict_messages(messages):
        payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
        metadata = message.get("metadata", {}) if isinstance(message.get("metadata"), dict) else {}
        sender = message.get("from_agent") or message.get("sender_agent")
        receiver = message.get("to_agent") or message.get("receiver_agent")
        theme = _conflict_theme(sender, receiver)
        cluster = clusters.setdefault(
            theme,
            {
                "theme": theme,
                "agents": set(),
                "count": 0,
                "candidate_ids": set(),
                "evidence": [],
            },
        )
        cluster["count"] += 1
        cluster["agents"].update(str(item) for item in (sender, receiver) if item)
        candidate_id = (
            payload.get("candidate_id")
            or payload.get("plan_id")
            or metadata.get("candidate_id")
        )
        if candidate_id:
            cluster["candidate_ids"].add(str(candidate_id))
        argument = payload.get("argument") or payload.get("reason")
        if argument:
            cluster["evidence"].append(str(argument))

    rows = []
    for cluster in clusters.values():
        rows.append(
            {
                "theme": cluster["theme"],
                "agents": sorted(cluster["agents"]),
                "count": cluster["count"],
                "candidate_ids": sorted(cluster["candidate_ids"]),
                "evidence": cluster["evidence"],
            }
        )
    return sorted(rows, key=lambda item: (-int(item["count"]), str(item["theme"])))


def _build_debate_summary(
    scheduling: dict[str, Any],
    messages: list[dict[str, Any]],
    judge: dict[str, Any],
) -> dict[str, Any]:
    debate = _section(scheduling, "a2a_debate")
    debate = debate if isinstance(debate, dict) else {}
    topics = _cluster_conflict_topics(messages)
    conflicts = _explicit_conflict_messages(messages)
    return {
        "conflict_count": len(conflicts) if messages else debate.get("conflict_count", "-"),
        "artifact_conflict_count": debate.get("conflict_count", "-"),
        "topics": [item["theme"] for item in topics],
        "compromise_candidate": debate.get("recommended_candidate_id") or "-",
        "debate_status": debate.get("status") or "-",
        "judge_decision": judge.get("decision") or "-",
        "judge_selected_plan_id": judge.get("selected_plan_id") or "-",
    }


def _render_flow_overview(opinions: list[dict[str, Any]]) -> None:
    st.subheader("多智能体流程总览")
    opinions_by_agent = {item.get("agent_name"): item for item in opinions}
    rows = []
    for agent in AGENT_ORDER:
        opinion = opinions_by_agent.get(agent, {})
        metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
        rows.append(
            {
                "智能体名称": display_agent_name(agent),
                "中文职责": AGENT_ROLES[agent],
                "LLM 状态": _source_label(metadata.get("llm_source")),
                "是否产出意见": "是" if opinion else "否",
                "是否参与裁决": "是" if agent != "ReportAgent" else "否，负责报告复盘",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("流程链：" + " → ".join(display_agent_name(agent) for agent in AGENT_ORDER))


def _render_opinion_table(opinions: list[dict[str, Any]]) -> None:
    st.subheader("多智能体协作意见表")
    rows = []
    for opinion in opinions:
        metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
        agent = opinion.get("agent_name", "-")
        rows.append(
            {
                "智能体": display_agent_name(agent),
                "角色": AGENT_ROLES.get(agent, "-"),
                "关注目标": project_display_text(
                    AGENT_OBJECTIVES.get(agent, opinion.get("objective", "-"))
                ),
                "立场": _position_label(opinion.get("position")),
                "意见摘要": project_display_text(opinion.get("reason", "-")),
                "证据来源": _evidence_summary(opinion),
                "置信度": opinion.get("confidence", "-"),
                "LLM 来源": _source_label(metadata.get("llm_source")),
                "调用状态": "成功" if metadata.get("llm_success") else "失败或兜底",
                "关联方案": short_id(opinion.get("plan_id"), "plan"),
                "意见来源": _source_label(
                    metadata.get("opinion_source", "real_agent_output")
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_collaboration_chain(messages: list[dict[str, Any]]) -> None:
    st.subheader("合作链路展示")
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
    st.dataframe(
        pd.DataFrame(
            [
                (display_agent_name(agent), description)
                for agent, description in chain_rows
            ],
            columns=["智能体", "协作信息流"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    message_rows = []
    for message in messages:
        payload = message.get("payload", {}) if isinstance(message.get("payload"), dict) else {}
        content = message.get("content", {}) if isinstance(message.get("content"), dict) else {}
        sender = message.get("from_agent") or message.get("sender_agent")
        receiver = message.get("to_agent") or message.get("receiver_agent")
        message_rows.append(
            {
                "消息方向": (
                    f"{display_agent_name(sender)} → {display_agent_name(receiver)}"
                ),
                "消息类型": _position_label(
                    payload.get("position") or message.get("message_type")
                ),
                "协作意图": project_display_text(message.get("intent")),
                "内容摘要": project_display_text(
                    payload.get("reason")
                    or content.get("summary")
                    or str(content or payload)[:160]
                ),
                "协商轮次": payload.get(
                    "round_id",
                    (message.get("metadata") or {}).get("round_id"),
                ),
                "方案版本": payload.get("plan_version"),
                "候选方案": short_id(payload.get("candidate_id"), "candidate"),
                "立场": _position_label(payload.get("position")),
                "效用变化": payload.get("utility_change"),
            }
        )
    if message_rows:
        with st.expander("查看 A2A 消息流", expanded=False):
            st.dataframe(pd.DataFrame(message_rows), use_container_width=True, hide_index=True)


def _render_debate_rounds(
    scheduling: dict[str, Any],
    messages: list[dict[str, Any]],
    judge: dict[str, Any],
) -> None:
    """Render real analysis, challenge, compromise, and Judge evidence."""

    debate = _section(scheduling, "a2a_debate")
    debate = debate if isinstance(debate, dict) else {}
    if not debate and not messages:
        return
    summary = _build_debate_summary(scheduling, messages, judge)
    st.subheader("真实 A2A Debate 摘要")
    cols = st.columns(5)
    cols[0].metric("Debate 轮数", debate.get("round_count", 0))
    cols[1].metric("Round1 冲突数", summary["conflict_count"])
    cols[2].metric("冲突主题数", len(summary["topics"]))
    cols[3].metric(
        "折中候选",
        short_id(summary["compromise_candidate"], "candidate"),
    )
    cols[4].metric("Debate 状态", _status_label(summary["debate_status"]))
    judge_cols = st.columns(2)
    judge_cols[0].metric("裁决状态", _status_label(summary["judge_decision"]))
    judge_cols[1].metric(
        "最终裁决候选",
        short_id(summary["judge_selected_plan_id"], "candidate"),
    )
    st.write("冲突主题：" + ("；".join(summary["topics"]) if summary["topics"] else "-"))
    st.caption(
        f"冲突数按真实 Round1 oppose/warning 消息计数；artifact 记录值："
        f"{summary['artifact_conflict_count']}。"
    )
    rows = []
    for message in messages:
        payload = message.get("payload", {}) if isinstance(message, dict) else {}
        rows.append(
            {
                "协商轮次": payload.get("round_id"),
                "发送方": display_agent_name(message.get("from_agent")),
                "接收方": display_agent_name(message.get("to_agent")),
                "立场": _position_label(payload.get("position")),
                "候选方案": short_id(payload.get("candidate_id"), "candidate"),
                "论据": project_display_text(
                    payload.get("argument") or payload.get("reason")
                ),
                "置信度": message.get("confidence"),
                "效用变化": payload.get("utility_change"),
            }
        )
    if rows:
        with st.expander("查看三轮 Debate 消息明细", expanded=False):
            st.dataframe(
                pd.DataFrame(rows).sort_values("协商轮次"),
                use_container_width=True,
                hide_index=True,
            )
    utility = debate.get("utility_change_by_candidate", {})
    if utility:
        utility_frame = pd.DataFrame(
            {
                "候选方案": [
                    short_id(value, "candidate")
                    for value in utility
                ],
                "效用变化": list(utility.values()),
            }
        ).set_index("候选方案")
        st.bar_chart(utility_frame)


def _render_game_matrix(messages: list[dict[str, Any]], judge: dict[str, Any]) -> None:
    st.subheader("真实冲突主题聚类")
    topics = _cluster_conflict_topics(messages)
    if not topics:
        st.info("真实 Debate 消息中未记录明确的 oppose/warning 冲突，未生成推测性冲突主题。")
        return
    rows = []
    for topic in topics:
        rows.append(
            {
                "博弈主题": topic["theme"],
                "参与智能体": " / ".join(
                    display_agent_name(agent) for agent in topic["agents"]
                ) or "-",
                "冲突消息数": topic["count"],
                "涉及候选": "、".join(
                    short_id(value, "candidate")
                    for value in topic["candidate_ids"]
                ) or "-",
                "真实论据摘录": project_display_text(
                    _short_error(topic["evidence"][0], 180)
                )
                if topic["evidence"]
                else "-",
                "综合裁决结果": _status_label(judge.get("decision")),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("聚类依据仅来自真实 Debate 的 Round1 oppose/warning 消息与发送方/接收方目标。")


def _build_judge_explanation(
    scheduling: dict[str, Any],
    judge: dict[str, Any],
) -> dict[str, Any]:
    selected_plan_id = judge.get("selected_plan_id") or "-"
    trace = _section(scheduling, "optimization_trace")
    trace = trace if isinstance(trace, dict) else {}
    final_plan_id = (
        scheduling.get("adopted_optimized_plan_id")
        or trace.get("final_plan_id")
        or scheduling.get("best_plan_id")
        or "-"
    )
    selected_evaluation = next(
        (
            item
            for item in _candidate_sources(scheduling)
            if str(item.get("plan_id")) == str(selected_plan_id)
        ),
        {},
    )
    feasible = _nested_value(selected_evaluation, "feasible") if selected_evaluation else None
    if feasible is None and selected_evaluation:
        feasible = _nested_value(selected_evaluation, "hard_constraint_feasible")

    if selected_plan_id == "-":
        execution_explanation = "-"
    elif final_plan_id != "-" and str(final_plan_id) != str(selected_plan_id):
        execution_explanation = (
            f"综合裁决选择的是候选 {short_id(selected_plan_id, 'candidate')}，"
            "但未直接作为最终执行方案；"
            f"闭环优化器随后生成并校验了新方案 "
            f"{short_id(final_plan_id, 'plan')}。"
        )
    elif judge.get("plan_replaced") is True:
        execution_explanation = "裁决证据记录候选已被替换为裁决方案。"
    elif judge.get("plan_replaced") is False:
        execution_explanation = (
            "裁决证据记录该候选未被直接替换；它作为后续优化与验证的起点，"
            "没有被综合裁决器直接改写。"
        )
    else:
        execution_explanation = "-"

    if feasible is True:
        guard_explanation = "候选评估记录硬约束可行，允许其继续进入后续流程。"
    elif feasible is False:
        guard_explanation = (
            "候选评估记录硬约束不可行，不能把该候选直接视为可执行终态；"
            "必须继续优化、验证或人工复核。"
        )
    else:
        guard_explanation = "候选评估中未提供明确的硬约束可行性证据。"

    decision = str(judge.get("decision") or "-")
    llm_metadata = judge.get("llm_metadata", {})
    llm_metadata = llm_metadata if isinstance(llm_metadata, dict) else {}
    return {
        "selected_plan_id": selected_plan_id,
        "final_plan_id": final_plan_id,
        "decision": decision,
        "decision_source": judge.get("decision_source")
        or llm_metadata.get("llm_source")
        or "-",
        "selection_reason": judge.get("effective_selection_reason")
        or judge.get("selection_reason")
        or judge.get("reason")
        or "-",
        "selection_mechanism": judge.get("effective_selection_reason")
        or judge.get("selection_reason")
        or "-",
        "not_directly_executed_reason": execution_explanation,
        "status_explanation": DECISION_EXPLANATIONS.get(
            decision,
            "该状态没有预设解释，请以 Judge 原始裁决字段为准。",
        ),
        "feasibility_guard": guard_explanation,
        "other_candidates": judge.get("rejected_reason")
        or "未记录逐候选拒绝理由；请结合候选排名、硬约束状态和 Judge 原始理由查看。",
    }


def _selected_candidate_opinion_agents(
    opinions: list[dict[str, Any]],
    selected_plan_id: object,
) -> dict[str, list[str]]:
    """Group only opinions explicitly attached to the Judge-selected candidate."""

    selected = str(selected_plan_id or "")
    grouped: dict[str, set[str]] = {
        "support": set(),
        "risk": set(),
        "suggest": set(),
    }
    if not selected or selected == "-":
        return {key: [] for key in grouped}
    for opinion in opinions:
        if not isinstance(opinion, dict):
            continue
        candidate = (
            opinion.get("candidate_id")
            or opinion.get("selected_plan_id")
            or opinion.get("plan_id")
        )
        if not candidate or str(candidate) != selected:
            continue
        agent = opinion.get("agent_name")
        if not agent:
            continue
        position = str(opinion.get("position") or "")
        if position == "support":
            grouped["support"].add(str(agent))
        if position in {"oppose", "warning"} or opinion.get("risks"):
            grouped["risk"].add(str(agent))
        if position == "suggest":
            grouped["suggest"].add(str(agent))
    return {key: sorted(values) for key, values in grouped.items()}


def _render_judge_panel(opinions: list[dict[str, Any]], judge: dict[str, Any], scheduling: dict[str, Any]) -> None:
    st.subheader("JudgeAgent 裁决解释")
    explanation = _build_judge_explanation(scheduling, judge)
    plan_fields = plan_display_fields(explanation["selected_plan_id"])
    selected_evaluation = next(
        (
            item
            for item in _candidate_sources(scheduling)
            if str(item.get("plan_id")) == str(explanation["selected_plan_id"])
        ),
        {},
    )
    selected_score = _score_value(
        selected_evaluation,
        ("initial_score", "base_score", "objective_score", "total_score"),
    )
    selected_agents = _selected_candidate_opinion_agents(
        opinions,
        explanation["selected_plan_id"],
    )
    supporting = selected_agents["support"]
    risky = selected_agents["risk"]
    suggesting = selected_agents["suggest"]
    cols = st.columns(4)
    cols[0].metric("Judge 选择候选", plan_fields["方案名称"])
    cols[1].metric("候选初始得分", selected_score)
    cols[2].metric("裁决结果", _status_label(explanation["decision"]))
    cols[3].metric("裁决来源", _source_label(explanation["decision_source"]))
    st.caption(f"候选方案编号：{short_id(explanation['selected_plan_id'], 'candidate')}")
    st.write(
        "明确支持该方案的智能体："
        + ("、".join(display_agent_name(agent) for agent in supporting) or "-")
    )
    st.write(
        "反对或提供风险证据的智能体："
        + ("、".join(display_agent_name(agent) for agent in risky) or "-")
    )
    st.write(
        "提出条件性建议的智能体："
        + ("、".join(display_agent_name(agent) for agent in suggesting) or "-")
    )
    st.markdown(
        "**为什么选择这个候选：** "
        + project_display_text(explanation["selection_reason"])
    )
    st.markdown(
        "**选择机制记录：** "
        + project_display_text(explanation["selection_mechanism"])
    )
    st.markdown(
        "**为什么没有直接执行：** "
        + project_display_text(explanation["not_directly_executed_reason"])
    )
    st.markdown(
        "**当前裁决状态含义：** "
        + project_display_text(explanation["status_explanation"])
    )
    st.markdown(
        "**可行性守卫：** "
        + project_display_text(explanation["feasibility_guard"])
    )
    st.markdown(
        "**其他候选：** "
        + project_display_text(explanation["other_candidates"])
    )
    if judge.get("key_risks"):
        st.warning(
            "初始裁决风险（候选阶段）："
            + "；".join(
                project_display_text(item)
                for item in judge.get("key_risks", [])
            )
        )
    with st.expander("裁决状态口径", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {"状态": status, "含义": DECISION_EXPLANATIONS[status]}
                    for status in ("manual_review", "acceptable", "approved", "approve_with_conditions")
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    render_json_expander("JudgeAgent 原始裁决 JSON", judge)


def _last_round_score(trace: dict[str, Any]) -> float | str:
    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    for item in reversed(rounds):
        if isinstance(item, dict) and isinstance(item.get("best_score"), (int, float)):
            return round(float(item["best_score"]), 4)
    return "-"


def _first_round_score(trace: dict[str, Any]) -> float | str:
    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    for item in rounds:
        if isinstance(item, dict) and isinstance(item.get("best_score"), (int, float)):
            return round(float(item["best_score"]), 4)
    return "-"


def _directive_summary(judge: dict[str, Any], scheduling: dict[str, Any]) -> tuple[int, str, str]:
    actions = judge.get("optimization_actions", []) if isinstance(judge, dict) else []
    source = "JudgeAgent"
    if not isinstance(actions, list) or not actions:
        advice = _section(scheduling, "llm_optimization_advice")
        actions = advice.get("optimization_directives", []) if isinstance(advice, dict) else []
        source = "LLMOptimizationAdvisor"
    actions = [item for item in actions if isinstance(item, dict)]
    parameters = []
    for item in actions:
        target = item.get("target")
        parameter = item.get("parameter")
        if parameter:
            parameters.append(f"{target}.{parameter}" if target else str(parameter))
    summary = "、".join(dict.fromkeys(parameters)) if parameters else "-"
    return len(actions), summary, source if actions else "-"


def _build_optimization_trajectory(
    scheduling: dict[str, Any],
    simulation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build the complete evidence chain from recorded scheduling/simulation fields."""

    trace = _section(scheduling, "optimization_trace")
    trace = trace if isinstance(trace, dict) else {}
    debate = _section(scheduling, "a2a_debate")
    debate = debate if isinstance(debate, dict) else {}
    judge = _section(scheduling, "judge_decision")
    judge = judge if isinstance(judge, dict) else {}
    baseline = scheduling.get("baseline_plan", {}) if isinstance(scheduling, dict) else {}
    baseline = baseline if isinstance(baseline, dict) else {}
    initial_plan_id = baseline.get("plan_id") or trace.get("initial_plan_id") or "-"
    initial_score = baseline.get("score")
    if not isinstance(initial_score, (int, float)):
        initial_score = _first_round_score(trace)
    final_plan_id = trace.get("final_plan_id") or scheduling.get("best_plan_id") or "-"
    final_score = scheduling.get("best_score")
    if not isinstance(final_score, (int, float)):
        final_score = _last_round_score(trace)
    directive_count, parameters, directive_source = _directive_summary(judge, scheduling)

    sim_metadata = simulation.get("metadata", {}) if isinstance(simulation, dict) else {}
    sim_metadata = sim_metadata if isinstance(sim_metadata, dict) else {}
    sim_gate = simulation.get("quality_gate", {}) if isinstance(simulation, dict) else {}
    sim_gate = sim_gate if isinstance(sim_gate, dict) else {}
    sim_plan_id = (
        scheduling.get("final_executed_plan_id")
        or simulation.get("final_plan_id")
        or sim_metadata.get("final_plan_id")
        or "-"
    )
    sim_status = (
        "通过" if sim_gate.get("accepted") is True else "未通过"
        if sim_gate.get("accepted") is False
        else "-"
    )
    sim_evidence = "-"
    if simulation:
        sim_evidence = (
            f"完成率={_value_or_dash(simulation.get('completion_rate'))}，"
            f"完成={_value_or_dash(simulation.get('completed_task_count'))}，"
            f"失败={_value_or_dash(simulation.get('failed_task_count'))}"
        )

    return [
        {
            "阶段": "初始方案",
            "plan_id": initial_plan_id,
            "状态/结果": trace.get("initial_quality_level") or "-",
            "得分/数量": round(float(initial_score), 4)
            if isinstance(initial_score, (int, float))
            else "-",
            "真实依据": "baseline_plan / optimization_trace",
        },
        {
            "阶段": "Debate 折中候选",
            "plan_id": debate.get("recommended_candidate_id") or "-",
            "状态/结果": debate.get("status") or "-",
            "得分/数量": _value_or_dash(
                (debate.get("utility_change_by_candidate") or {}).get(
                    debate.get("recommended_candidate_id")
                )
                if isinstance(debate.get("utility_change_by_candidate"), dict)
                else None
            ),
            "真实依据": "a2a_debate.recommended_candidate_id",
        },
        {
            "阶段": "Judge 选择",
            "plan_id": judge.get("selected_plan_id") or "-",
            "状态/结果": judge.get("decision") or "-",
            "得分/数量": "-",
            "真实依据": f"decision_source={judge.get('decision_source') or '-'}",
        },
        {
            "阶段": "OptimizationDirective",
            "plan_id": "-",
            "状态/结果": directive_source,
            "得分/数量": directive_count if directive_count else "-",
            "真实依据": parameters,
        },
        {
            "阶段": "新方案",
            "plan_id": final_plan_id,
            "状态/结果": trace.get("final_quality_level")
            or scheduling.get("quality_level")
            or "-",
            "得分/数量": round(float(final_score), 4)
            if isinstance(final_score, (int, float))
            else "-",
            "真实依据": f"stopped_reason={trace.get('stopped_reason') or '-'}",
        },
        {
            "阶段": "最终仿真",
            "plan_id": sim_plan_id,
            "状态/结果": sim_status,
            "得分/数量": _value_or_dash(simulation.get("completion_rate"))
            if isinstance(simulation, dict)
            else "-",
            "真实依据": sim_evidence,
        },
    ]


def _render_optimization_trajectory(
    scheduling: dict[str, Any],
    simulation: dict[str, Any],
) -> None:
    st.subheader("从候选到执行的完整优化轨迹")
    rows = _build_optimization_trajectory(scheduling, simulation)
    technical_frame = pd.DataFrame(rows)
    frame = technical_frame.copy()
    stage_labels = {
        "Debate 折中候选": "多轮协商折中候选",
        "Judge 选择": "综合裁决选择",
        "OptimizationDirective": "结构化优化指令",
    }
    frame["阶段"] = frame["阶段"].map(lambda value: stage_labels.get(value, value))
    frame["方案版本编号"] = [
        short_id(
            row.get("plan_id"),
            "candidate" if row.get("阶段") in {"Debate 折中候选", "Judge 选择"} else "plan",
        )
        for row in rows
    ]
    frame["状态/结果"] = frame["状态/结果"].map(display_status)
    frame["得分/数量"] = frame["得分/数量"].map(str)
    frame["证据摘要"] = frame["真实依据"].map(_trajectory_evidence_label)
    st.dataframe(
        frame[["阶段", "方案版本编号", "状态/结果", "得分/数量", "证据摘要"]],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "该链只连接运行证据中已有的方案版本、指令数量和仿真结果；"
        "缺失节点显示“-”，不会推断未记录的执行步骤。"
    )
    with st.expander("优化轨迹技术追溯字段", expanded=False):
        st.dataframe(technical_frame, use_container_width=True, hide_index=True)


def _trajectory_evidence_label(value: object) -> str:
    text = str(value or "-")
    labels = {
        "baseline_plan / optimization_trace": "初始计划与闭环优化轨迹",
        "a2a_debate.recommended_candidate_id": "多智能体协商折中结果",
    }
    if text in labels:
        return labels[text]
    if text.startswith("decision_source="):
        return "综合裁决来源：" + display_status(text.split("=", 1)[1])
    if text.startswith("stopped_reason="):
        return "闭环停止原因：" + display_status(text.split("=", 1)[1])
    return project_display_text(text)


def _render_optimization_advisor_panel(scheduling: dict[str, Any]) -> None:
    st.subheader("大模型优化顾问建议")
    advice = _section(scheduling, "llm_optimization_advice")
    trace = _section(scheduling, "optimization_trace")
    adjustments = _section(scheduling, "llm_score_adjustments")
    gate = _section(scheduling, "plan_quality_gate")
    advice = advice if isinstance(advice, dict) else {}
    trace = trace if isinstance(trace, dict) else {}
    adjustments = adjustments if isinstance(adjustments, list) else []
    gate = gate if isinstance(gate, dict) else {}
    if not any([advice, trace, adjustments, gate]):
        st.info("本次运行尚未读取到优化闭环证据。系统仍可展示多智能体协作与裁决过程。")
        return
    cols = st.columns(4)
    cols[0].metric(
        "质量等级",
        display_status(gate.get("quality_level", "-")) if isinstance(gate, dict) else "-",
    )
    cols[1].metric(
        "建议来源",
        _source_label(advice.get("advisor_source", "-")) if isinstance(advice, dict) else "-",
    )
    cols[2].metric("是否影响排序", "是" if trace.get("changed_by_llm_guidance") else "否")
    cols[3].metric("得分提升", trace.get("score_improvement", "-"))
    if isinstance(advice, dict) and advice.get("explanation"):
        st.markdown(project_display_text(advice["explanation"]))
    directive_rows = [
        {
            "优化动作": display_status(item.get("action")),
            "原因": project_display_text(item.get("reason")),
            "预期效果": project_display_text(item.get("expected_effect")),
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


def _contribution_status(item: dict[str, Any]) -> str:
    for key in ("verification_status", "contribution_status", "status"):
        value = item.get(key)
        if value in CONTRIBUTION_STATUS_LABELS:
            return str(value)
    accepted = item.get("accepted_directive_count")
    effective = item.get("effective")
    if isinstance(accepted, (int, float)) and accepted > 0:
        if effective is True:
            return "direct_verified"
        if effective is False:
            return "adopted_no_observed_gain"
    if item.get("validator_rejected") is True:
        return "rejected_by_validator"
    if item.get("adopted") is False:
        return "proposed_not_adopted"
    return "-"


def _build_contribution_rows(scheduling: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose evidence-backed contribution states without inventing percentages."""

    report = _section(scheduling, "agent_contribution_report")
    contributions = report.get("contributions", []) if isinstance(report, dict) else []
    rows = []
    for item in contributions:
        if not isinstance(item, dict):
            continue
        status = _contribution_status(item)
        parameters = item.get("accepted_parameters", [])
        rows.append(
            {
                "智能体": display_agent_name(item.get("agent_name")),
                "目标指标": project_display_text(item.get("objective") or "-"),
                "贡献证据状态": CONTRIBUTION_STATUS_LABELS.get(status, "-"),
                "证据状态代码": status,
                "优化前": _value_or_dash(item.get("before")),
                "优化后": _value_or_dash(item.get("after")),
                "采纳指令数": _value_or_dash(item.get("accepted_directive_count")),
                "采纳参数": "、".join(display_field_name(value) for value in parameters)
                if isinstance(parameters, list) and parameters
                else "-",
                "系统证据声明": project_display_text(item.get("claim") or "-"),
            }
        )
    return rows


def _render_contribution_evidence(scheduling: dict[str, Any]) -> None:
    report = _section(scheduling, "agent_contribution_report")
    if not isinstance(report, dict) or not report:
        return
    st.subheader("智能体贡献证据")
    rows = _build_contribution_rows(scheduling)
    cols = st.columns(4)
    cols[0].metric(
        "初始方案",
        short_id(report.get("baseline_plan_id"), "plan"),
    )
    cols[1].metric(
        "最终方案",
        short_id(report.get("final_plan_id"), "plan"),
    )
    structural_change = report.get("plan_structurally_changed")
    cols[2].metric(
        "结构是否变化",
        "是" if structural_change is True else "否" if structural_change is False else "-",
    )
    cols[3].metric("直接有效智能体数", _value_or_dash(report.get("effective_agent_count")))
    if rows:
        display_frame = pd.DataFrame(rows).drop(
            columns=["证据状态代码"],
            errors="ignore",
        )
        st.dataframe(display_frame, use_container_width=True, hide_index=True)
        with st.expander("贡献证据技术状态", expanded=False):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("贡献报告存在，但未包含逐智能体贡献明细。")
    st.caption(
        "贡献状态只依据已记录的指令采纳和指标前后值；不展示或补造智能体提升百分比。"
        f"联合结果：{display_status(report.get('joint_outcome'))}。"
        f"证据策略：{display_status(report.get('evidence_policy'))}"
    )


def _render_llm_status(opinions: list[dict[str, Any]]) -> None:
    st.subheader("LLM 调用状态与可信度说明")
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
                "智能体": display_agent_name(agent),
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
    return _selected_run_id()


def _result_for_run(run_id: str | None) -> dict[str, Any]:
    result = get_last_full_run_result() or {}
    if not isinstance(result, dict) or not run_id or str(result.get("run_id") or "") != str(run_id):
        return {}
    return result


def _judge_from_messages(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        payload = message.get("payload", {})
        payload = payload if isinstance(payload, dict) else {}
        metadata = message.get("metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        round_id = payload.get("round_id", metadata.get("round_id"))
        if (
            str(payload.get("position") or "") == "decide"
            or str(message.get("from_agent") or "") == "JudgeAgent"
            and str(round_id or "") == "3"
        ):
            return {
                "selected_plan_id": payload.get("candidate_id") or payload.get("plan_id"),
                "decision": payload.get("recommendation") or "judge_resolved",
                "reason": payload.get("argument") or payload.get("reason"),
                "key_risks": payload.get("risks", []),
                "recommended_actions": payload.get("action_items", []),
                "decision_source": (payload.get("metadata") or {}).get("llm_source")
                if isinstance(payload.get("metadata"), dict)
                else "-",
            }
    return {}


def _scheduling_summary(
    run_id: str | None = None,
    manifest: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    run_id = run_id or _selected_run_id()
    result = _result_for_run(run_id)
    scheduling = result.get("scheduling", {}) if isinstance(result, dict) else {}
    summary = dict(scheduling) if isinstance(scheduling, dict) else {}
    manifest = manifest or {}
    messages = messages or []
    derived_judge = _judge_from_messages(messages)
    judge = _section(summary, "judge_decision")
    judge = dict(judge) if isinstance(judge, dict) else {}
    if not judge and derived_judge:
        judge = derived_judge
    selected_candidate = (
        manifest.get("judge_selected_candidate_id")
        or judge.get("selected_plan_id")
    )
    if selected_candidate:
        judge.setdefault("selected_plan_id", selected_candidate)
        summary["judge_selected_candidate_id"] = selected_candidate
    if judge:
        summary["judge_decision"] = judge

    adopted_plan_id = manifest.get("adopted_optimized_plan_id")
    final_plan_id = manifest.get("simulation_final_plan_id")
    if adopted_plan_id:
        summary["adopted_optimized_plan_id"] = adopted_plan_id
        summary.setdefault("best_plan_id", adopted_plan_id)
    if final_plan_id:
        summary["final_executed_plan_id"] = final_plan_id
    if manifest.get("initial_best_plan_id"):
        baseline = summary.get("baseline_plan", {})
        baseline = dict(baseline) if isinstance(baseline, dict) else {}
        baseline.setdefault("plan_id", manifest["initial_best_plan_id"])
        summary["baseline_plan"] = baseline

    debate = _section(summary, "a2a_debate")
    debate = dict(debate) if isinstance(debate, dict) else {}
    if derived_judge or manifest.get("judge_selected_candidate_id"):
        debate["status"] = "judge_resolved"
        debate.setdefault("judge_round", 3)
        debate.setdefault("judge_selected_candidate_id", selected_candidate)
    if messages and not debate.get("messages"):
        debate["messages"] = messages
        rounds = [
            int((item.get("payload") or {}).get("round_id"))
            for item in messages
            if isinstance(item, dict)
            and isinstance(item.get("payload"), dict)
            and str((item.get("payload") or {}).get("round_id", "")).isdigit()
        ]
        if rounds:
            debate.setdefault("round_count", max(rounds))
    if debate:
        summary["a2a_debate"] = debate
    return summary


def _simulation_summary(
    run_id: str | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_id = run_id or _selected_run_id()
    result = _result_for_run(run_id)
    simulation = result.get("simulation", {}) if isinstance(result, dict) else {}
    summary = dict(simulation) if isinstance(simulation, dict) else {}
    final_plan_id = (manifest or {}).get("simulation_final_plan_id")
    if final_plan_id:
        summary.setdefault("final_plan_id", final_plan_id)
        metadata = summary.get("metadata", {})
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata.setdefault("final_plan_id", final_plan_id)
        summary["metadata"] = metadata
    return summary


def _judge_decision(
    scheduling: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scheduling = scheduling or _scheduling_summary()
    judge = _section(scheduling, "judge_decision")
    decision = dict(judge) if isinstance(judge, dict) else {}
    if not decision:
        decision = _judge_from_messages(messages or [])
    selected = (manifest or {}).get("judge_selected_candidate_id")
    if selected:
        decision.setdefault("selected_plan_id", selected)
    return decision


def _build_evidence_consistency(
    manifest: dict[str, Any],
    scheduling: dict[str, Any],
    final_acceptance: dict[str, Any],
) -> dict[str, Any]:
    judge = _section(scheduling, "judge_decision")
    judge = judge if isinstance(judge, dict) else {}
    debate = _section(scheduling, "a2a_debate")
    debate = debate if isinstance(debate, dict) else {}
    return {
        "initial_plan_id": manifest.get("initial_best_plan_id") or "-",
        "judge_selected_candidate_id": manifest.get("judge_selected_candidate_id")
        or judge.get("selected_plan_id")
        or "-",
        "optimized_plan_id": manifest.get("adopted_optimized_plan_id")
        or scheduling.get("adopted_optimized_plan_id")
        or scheduling.get("best_plan_id")
        or "-",
        "final_executed_plan_id": manifest.get("simulation_final_plan_id")
        or scheduling.get("final_executed_plan_id")
        or "-",
        "debate_status": debate.get("status") or "-",
        "planning_quality": final_acceptance.get("planning_quality") or "-",
        "execution_quality": final_acceptance.get("execution_quality") or "-",
        "final_status": final_acceptance.get("final_status") or "-",
        "initial_judge_risks": list(judge.get("key_risks", []) or []),
        "resolved_risks": list(final_acceptance.get("resolved_planning_risks", []) or []),
        "remaining_risks": list(final_acceptance.get("remaining_risks", []) or []),
    }


def _render_evidence_consistency(
    manifest: dict[str, Any],
    scheduling: dict[str, Any],
    final_acceptance: dict[str, Any],
) -> None:
    evidence = _build_evidence_consistency(manifest, scheduling, final_acceptance)
    st.subheader("同一运行的裁决与执行证据")
    plan_cols = st.columns(3)
    plan_cols[0].metric(
        "综合裁决候选",
        short_id(evidence["judge_selected_candidate_id"], "candidate"),
    )
    plan_cols[1].metric(
        "优化后计划",
        short_id(evidence["optimized_plan_id"], "plan"),
    )
    plan_cols[2].metric(
        "最终执行计划",
        short_id(evidence["final_executed_plan_id"], "plan"),
    )
    status_cols = st.columns(4)
    status_cols[0].metric("Debate", _status_label(evidence["debate_status"]))
    status_cols[1].metric("规划质量", _status_label(evidence["planning_quality"]))
    status_cols[2].metric("执行质量", _status_label(evidence["execution_quality"]))
    status_cols[3].metric("最终验收状态", _status_label(evidence["final_status"]))
    risk_rows = [
        {
            "风险阶段": "初始 Judge 风险",
            "风险": "；".join(
                project_display_text(item)
                for item in evidence["initial_judge_risks"]
            ) or "无",
        },
        {
            "风险阶段": "优化后已解决",
            "风险": "；".join(
                project_display_text(item)
                for item in evidence["resolved_risks"]
            ) or "无",
        },
        {
            "风险阶段": "最终仍存在",
            "风险": "；".join(
                project_display_text(item)
                for item in evidence["remaining_risks"]
            ) or "无",
        },
    ]
    st.dataframe(pd.DataFrame(risk_rows), use_container_width=True, hide_index=True)


def _position_label(position: object) -> str:
    return POSITION_LABELS.get(str(position), str(position or "-"))


def _status_label(status: object) -> str:
    return display_status(status)


def _source_label(source: object) -> str:
    raw = str(source or "未知")
    labels = {
        **SOURCE_LABELS,
        "real_agent_output": "智能体真实输出",
        "derived_from_agent_output": "由智能体输出归纳",
        "derived_agent_output": "智能体输出归纳",
        "algorithm_fallback": "确定性算法备用分析",
    }
    return labels.get(raw, display_status(raw))


def _short_error(error: object, limit: int = 120) -> str:
    if not error:
        return ""
    text = str(error)
    return text if len(text) <= limit else text[:limit] + "..."


def _value_or_dash(value: object) -> object:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return round(value, 4)
    return value


def _evidence_summary(opinion: dict[str, Any]) -> str:
    metadata = opinion.get("metadata", {}) if isinstance(opinion, dict) else {}
    evidence = opinion.get("evidence", {})
    if metadata.get("opinion_source"):
        return _source_label(metadata["opinion_source"])
    if isinstance(evidence, dict) and evidence:
        return "、".join(display_field_name(key) for key in list(evidence.keys())[:4])
    if isinstance(evidence, list) and evidence:
        return f"{len(evidence)} 条证据"
    return "智能体协作意见"
