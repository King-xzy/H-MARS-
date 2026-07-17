"""Tests for dashboard data adapters."""

from hmars.dashboard.data_adapters import (
    extract_best_plan_from_full_run,
    extract_warehouse_summary,
    normalize_simulation_frames,
    parse_a2a_messages,
    parse_a2a_opinions,
    parse_simulation_result,
)


def test_extract_warehouse_summary():
    result = extract_warehouse_summary({"success": True, "data": {"summary": {"robot_count": 2}}})
    assert result["robot_count"] == 2


def test_extract_best_plan_from_full_run():
    result = extract_best_plan_from_full_run({"data": {"scheduling": {"best_plan_id": "p1"}}})
    assert result["best_plan_id"] == "p1"


def test_parse_simulation_result():
    parsed = parse_simulation_result({"data": {"content": {"simulation_id": "s1", "metrics": {"completion_rate": 1}}}})
    assert parsed["simulation_id"] == "s1"
    assert parsed["metrics"]["completion_rate"] == 1


def test_parse_a2a_messages_and_missing_fields_do_not_crash():
    assert parse_a2a_messages({"data": {"content": {"messages": [{"from_agent": "A"}]}}})[0]["from_agent"] == "A"
    assert extract_warehouse_summary({}) == {}
    assert extract_best_plan_from_full_run({}) == {}
    assert parse_simulation_result({})["frames"] == []


def test_parse_a2a_json_list_artifact():
    content = {"data": {"content": [{"agent_name": "JudgeAgent", "metadata": {"llm_source": "real_api_failed"}}]}}
    opinions = parse_a2a_opinions(content)
    assert opinions[0]["agent_name"] == "JudgeAgent"
    assert opinions[0]["metadata"]["llm_source"] == "real_api_failed"


def test_parse_a2a_wrapped_opinion_artifact():
    content = {"data": {"content": {"run_id": "r1", "opinions": [{"agent_name": "OrderPriorityAgent"}]}}}
    opinions = parse_a2a_opinions(content)
    assert opinions == [{"agent_name": "OrderPriorityAgent"}]


def test_parse_a2a_nested_data_opinion_artifact():
    content = {"data": {"content": {"data": {"a2a_opinions": [{"agent_name": "TrafficSafetyAgent"}]}}}}
    opinions = parse_a2a_opinions(content)
    assert opinions == [{"agent_name": "TrafficSafetyAgent"}]


def test_normalize_simulation_frames_for_dynamic_playback():
    simulation = {
        "initial_plan_id": "plan-a",
        "frames": [
            {
                "time_step": 5,
                "robot_states": [
                    {
                        "robot_id": "robot_001",
                        "position": {"x": 1, "y": 2},
                        "battery": 80,
                        "status": "busy",
                        "current_task_id": "task_001",
                        "blocked": False,
                    }
                ],
                "task_states": [{"task_id": "task_001", "status": "completed"}],
                "active_events": [{"event_id": "event_1", "event_type": "robot_fault"}],
                "conflicts": [{"conflict_id": "c1"}],
                "metrics": {"completed_task_count": 1},
                "notes": ["ok"],
            }
        ],
        "replan_triggers": [{"time_step": 5, "event_id": "event_1", "reason": "fault"}],
        "replan_results": [{"reason": "fault", "old_plan_id": "plan-a", "new_plan_id": "plan-b", "success": True}],
    }

    frames = normalize_simulation_frames(simulation)

    assert frames[0]["time_step"] == 5
    assert frames[0]["robots"][0]["x"] == 1
    assert frames[0]["robots"][0]["task_id"] == "task_001"
    assert frames[0]["completed_tasks"] == ["task_001"]
    assert frames[0]["replan_triggered"] is True
    assert frames[0]["active_replan_result"]["new_plan_id"] == "plan-b"
