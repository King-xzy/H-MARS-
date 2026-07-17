"""Tests for evidence-backed collaboration and game dashboard helpers."""

from hmars.dashboard.components.agent_view import (
    _build_candidate_ranking_rows,
    _build_contribution_rows,
    _build_debate_summary,
    _build_judge_explanation,
    _build_optimization_trajectory,
    _cluster_conflict_topics,
    _selected_candidate_opinion_agents,
)


def _message(
    sender: str,
    receiver: str,
    position: str,
    *,
    round_id: int = 1,
    candidate_id: str = "global_game_balanced",
    argument: str = "recorded argument",
) -> dict:
    return {
        "from_agent": sender,
        "to_agent": receiver,
        "payload": {
            "round_id": round_id,
            "position": position,
            "candidate_id": candidate_id,
            "argument": argument,
        },
    }


def test_candidate_ranking_uses_real_fields_and_explicit_stances():
    scheduling = {
        "judge_decision": {
            "selected_plan_id": "global_game_balanced",
            "candidate_evaluations": [
                {
                    "plan_id": "global_game_balanced",
                    "strategy_name": "game_balanced",
                    "base_score": 0.81,
                    "feasible": True,
                },
                {
                    "plan_id": "global_nearest_greedy",
                    "strategy_name": "nearest_greedy",
                    "base_score": 0.78,
                    "canonical_score": 0.84,
                    "feasible": False,
                },
            ],
        }
    }
    opinions = [
        {
            "agent_name": "DispatcherAgent",
            "plan_id": "global_game_balanced",
            "position": "support",
        },
        {
            "agent_name": "RuleRAGAgent",
            "plan_id": "global_game_balanced",
            "position": "suggest",
        },
    ]
    messages = [
        _message(
            "ChargingResourceAgent",
            "OrderPriorityAgent",
            "oppose",
        )
    ]

    rows = _build_candidate_ranking_rows(scheduling, opinions, messages)
    balanced = next(item for item in rows if item["plan_id"] == "global_game_balanced")
    greedy = next(item for item in rows if item["plan_id"] == "global_nearest_greedy")

    assert balanced["中文名称"] == "博弈均衡调度方案"
    assert balanced["初始得分"] == 0.81
    assert balanced["canonical score"] == "-"
    assert balanced["硬约束状态"] == "通过"
    assert balanced["支持数"] == 1
    assert balanced["反对数"] == 1
    assert balanced["Judge 选中"] == "是"
    assert greedy["canonical score"] == 0.84
    assert greedy["硬约束状态"] == "未通过"


def test_candidate_ranking_does_not_invent_missing_values():
    scheduling = {
        "judge_decision": {
            "candidate_evaluations": [{"plan_id": "candidate_without_metrics"}]
        }
    }

    row = _build_candidate_ranking_rows(scheduling, [], [])[0]

    assert row["初始得分"] == "-"
    assert row["canonical score"] == "-"
    assert row["硬约束状态"] == "-"
    assert row["Judge 选中"] == "-"


def test_candidate_ranking_merges_game_scoring_canonical_and_hard_constraint():
    scheduling = {
        "game_scoring_result": {
            "scored_plans": [
                {
                    "plan_id": "global_game_balanced",
                    "strategy_name": "game_balanced",
                    "total_score": 0.83,
                    "metrics": {"canonical_score": 0.88},
                }
            ],
            "hard_constraint_results": [
                {"plan_id": "global_game_balanced", "feasible": True}
            ],
        },
        "judge_decision": {
            "selected_plan_id": "global_game_balanced",
            "candidate_evaluations": [
                {"plan_id": "global_game_balanced", "base_score": 0.82}
            ],
        },
    }

    row = _build_candidate_ranking_rows(scheduling, [], [])[0]

    assert row["初始得分"] == 0.82
    assert row["canonical score"] == 0.88
    assert row["硬约束状态"] == "通过"


def test_conflict_topics_use_round_one_explicit_messages_only():
    messages = [
        _message(
            "ChargingResourceAgent",
            "JudgeAgent",
            "oppose",
            round_id=0,
            argument="round zero risk",
        ),
        _message(
            "RobotResourceAgent",
            "OrderPriorityAgent",
            "oppose",
            argument="load challenge one",
        ),
        _message(
            "RobotResourceAgent",
            "OrderPriorityAgent",
            "oppose",
            argument="load challenge two",
        ),
        _message(
            "TrafficSafetyAgent",
            "JudgeAgent",
            "suggest",
            round_id=2,
        ),
    ]

    topics = _cluster_conflict_topics(messages)

    assert len(topics) == 1
    assert topics[0]["theme"] == "负载均衡 vs 订单效率"
    assert topics[0]["count"] == 2
    assert topics[0]["evidence"] == ["load challenge one", "load challenge two"]


def test_debate_summary_separates_handoff_status_from_judge_decision():
    messages = [
        _message("RuleRAGAgent", "DispatcherAgent", "oppose"),
        _message("OrderPriorityAgent", "JudgeAgent", "suggest", round_id=2),
    ]
    scheduling = {
        "a2a_debate": {
            "round_count": 3,
            "conflict_count": 1,
            "recommended_candidate_id": "global_game_balanced",
            "status": "awaiting_judge_round_3",
        }
    }
    judge = {
        "decision": "acceptable",
        "selected_plan_id": "global_game_balanced",
    }

    summary = _build_debate_summary(scheduling, messages, judge)

    assert summary["conflict_count"] == 1
    assert summary["debate_status"] == "awaiting_judge_round_3"
    assert summary["judge_decision"] == "acceptable"
    assert summary["topics"] == ["规则合规 vs 全局调度"]


def test_judge_explanation_distinguishes_selection_optimization_and_guard():
    scheduling = {
        "best_plan_id": "global_game_balanced__opt_r1",
        "optimization_trace": {"final_plan_id": "global_game_balanced__opt_r1"},
        "judge_decision": {
            "selected_plan_id": "global_game_balanced",
            "decision": "manual_review",
            "reason": "recorded selection reason",
            "selection_reason": "recorded selection mechanism",
            "plan_replaced": False,
            "candidate_evaluations": [
                {"plan_id": "global_game_balanced", "feasible": False}
            ],
        },
    }

    explanation = _build_judge_explanation(
        scheduling,
        scheduling["judge_decision"],
    )

    assert explanation["selection_reason"] == "recorded selection reason"
    assert "OptimizationLoop" in explanation["not_directly_executed_reason"]
    assert "人工复核" in explanation["status_explanation"]
    assert "feasible=false" in explanation["feasibility_guard"]


def test_judge_candidate_opinions_do_not_mix_other_candidates():
    opinions = [
        {
            "agent_name": "OrderPriorityAgent",
            "plan_id": "selected_plan",
            "position": "support",
        },
        {
            "agent_name": "TrafficSafetyAgent",
            "plan_id": "other_plan",
            "position": "oppose",
        },
        {
            "agent_name": "ChargingResourceAgent",
            "plan_id": "selected_plan",
            "position": "warning",
        },
        {
            "agent_name": "RuleRAGAgent",
            "position": "oppose",
        },
    ]

    grouped = _selected_candidate_opinion_agents(opinions, "selected_plan")

    assert grouped["support"] == ["OrderPriorityAgent"]
    assert grouped["risk"] == ["ChargingResourceAgent"]
    assert grouped["suggest"] == []


def test_optimization_trajectory_connects_recorded_plan_ids_and_simulation():
    scheduling = {
        "best_plan_id": "plan_opt",
        "best_score": 0.91,
        "baseline_plan": {"plan_id": "plan_initial", "score": 0.82},
        "a2a_debate": {
            "recommended_candidate_id": "plan_compromise",
            "status": "awaiting_judge_round_3",
            "utility_change_by_candidate": {"plan_compromise": 0.12},
        },
        "judge_decision": {
            "selected_plan_id": "plan_compromise",
            "decision": "approved",
            "decision_source": "real_api",
            "optimization_actions": [
                {"target": "mrta", "parameter": "global_load_penalty"}
            ],
        },
        "optimization_trace": {
            "initial_plan_id": "plan_initial",
            "initial_quality_level": "acceptable",
            "final_plan_id": "plan_opt",
            "final_quality_level": "approved",
            "stopped_reason": "quality_target_reached",
        },
    }
    simulation = {
        "completion_rate": 1.0,
        "completed_task_count": 40,
        "failed_task_count": 0,
        "metadata": {"final_plan_id": "plan_runtime"},
        "quality_gate": {"accepted": True},
    }

    rows = _build_optimization_trajectory(scheduling, simulation)

    assert [item["阶段"] for item in rows] == [
        "初始方案",
        "Debate 折中候选",
        "Judge 选择",
        "OptimizationDirective",
        "新方案",
        "最终仿真",
    ]
    assert rows[0]["plan_id"] == "plan_initial"
    assert rows[3]["得分/数量"] == 1
    assert rows[4]["plan_id"] == "plan_opt"
    assert rows[5]["plan_id"] == "plan_runtime"
    assert rows[5]["状态/结果"] == "通过"


def test_contribution_rows_keep_evidence_statuses_without_percent_column():
    scheduling = {
        "agent_contribution_report": {
            "contributions": [
                {
                    "agent_name": "ChargingResourceAgent",
                    "objective": "energy_risk",
                    "accepted_directive_count": 2,
                    "effective": True,
                    "before": 9.8,
                    "after": 8.3,
                },
                {
                    "agent_name": "TrafficSafetyAgent",
                    "objective": "traffic_conflicts",
                    "accepted_directive_count": 1,
                    "effective": False,
                    "before": 0,
                    "after": 0,
                },
                {
                    "agent_name": "RuleRAGAgent",
                    "objective": "rule_compliance",
                    "verification_status": "joint_verified",
                },
            ]
        }
    }

    rows = _build_contribution_rows(scheduling)

    assert rows[0]["证据状态代码"] == "direct_verified"
    assert rows[1]["证据状态代码"] == "adopted_no_observed_gain"
    assert rows[2]["证据状态代码"] == "joint_verified"
    assert all("提升百分比" not in row for row in rows)
