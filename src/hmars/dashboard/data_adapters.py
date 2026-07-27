"""Adapters from FastAPI/artifact responses to dashboard-friendly data."""

from __future__ import annotations

from typing import Any


def _data(api_response: dict[str, Any] | None) -> Any:
    if not isinstance(api_response, dict):
        return {}
    return api_response.get("data", api_response)


def extract_warehouse_summary(api_response: dict[str, Any]) -> dict[str, Any]:
    """Extract warehouse summary from API response."""

    data = _data(api_response)
    if not isinstance(data, dict):
        return {}
    return data.get("summary", data)


def extract_best_plan_from_full_run(result: dict[str, Any]) -> dict[str, Any]:
    """Extract best plan summary from a full-run response."""

    data = _data(result)
    if not isinstance(data, dict):
        return {}
    scheduling = data.get("scheduling", {})
    if isinstance(scheduling, dict):
        return scheduling
    return {}


def extract_simulation_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Extract simulation summary from a full-run or simulation response."""

    data = _data(result)
    if not isinstance(data, dict):
        return {}
    simulation = data.get("simulation", data)
    return simulation if isinstance(simulation, dict) else {}


def extract_artifact_list(api_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract artifact rows from API response."""

    data = _data(api_response)
    if not isinstance(data, dict):
        return []
    artifacts = data.get("artifacts", [])
    return artifacts if isinstance(artifacts, list) else []


def parse_schedule_artifact(content: dict[str, Any] | list[Any]) -> dict[str, Any] | list[Any]:
    """Parse a schedule artifact or artifact content response."""

    if isinstance(content, list):
        return content
    data = _data(content)
    if isinstance(data, dict) and "content" in data:
        data = data.get("content")
    if (
        isinstance(data, dict)
        and "data" in data
        and isinstance(data.get("data"), (dict, list))
        and any(key in data for key in ("run_id", "plan_version", "source"))
    ):
        data = data.get("data")
    return data if isinstance(data, (dict, list)) else {}


def parse_simulation_result(content: dict[str, Any]) -> dict[str, Any]:
    """Parse a simulation result artifact."""

    data = parse_schedule_artifact(content)
    if not isinstance(data, dict):
        data = {}
    return {
        "simulation_id": data.get("simulation_id"),
        "initial_plan_id": data.get("initial_plan_id"),
        "final_plan_id": data.get("final_plan_id"),
        "frames": data.get("frames", []),
        "injected_events": data.get("injected_events", []),
        "replan_triggers": data.get("replan_triggers", []),
        "replan_results": data.get("replan_results", []),
        "completed_tasks": data.get("completed_tasks", []),
        "failed_tasks": data.get("failed_tasks", []),
        "metrics": data.get("metrics", {}),
        "quality_report": data.get("quality_report", {}),
        "quality_gate": data.get("quality_gate", {}),
        "runtime_conflict_report": data.get("runtime_conflict_report", {}),
        "run_id": data.get("run_id"),
        "plan_version": data.get("plan_version"),
        "report": data.get("report", ""),
        "saved_path": data.get("saved_path"),
    }


def normalize_simulation_frames(simulation: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize backend simulation frames for timeline playback in the dashboard."""

    if not isinstance(simulation, dict):
        return []
    frames = simulation.get("frames", [])
    if not isinstance(frames, list):
        return []

    triggers_by_time: dict[int, dict[str, Any]] = {}
    for trigger in simulation.get("replan_triggers", []):
        if isinstance(trigger, dict):
            time_step = _safe_int(trigger.get("time_step"))
            if time_step is not None:
                triggers_by_time[time_step] = trigger

    results_by_time = _replan_results_by_time(simulation.get("replan_results", []), triggers_by_time)
    current_plan_id = simulation.get("initial_plan_id") or simulation.get("final_plan_id")
    normalized: list[dict[str, Any]] = []
    previous_completed: set[str] = set()
    previous_failed: set[str] = set()

    for frame in frames:
        if not isinstance(frame, dict):
            continue
        time_step = _safe_int(frame.get("time_step")) or 0
        active_trigger = triggers_by_time.get(time_step)
        active_result = results_by_time.get(time_step)
        result_metadata = active_result.get("metadata", {}) if isinstance(active_result, dict) else {}
        if (
            active_result
            and active_result.get("success")
            and active_result.get("new_plan_id")
            and isinstance(result_metadata, dict)
            and result_metadata.get("execution_plan_applied")
        ):
            current_plan_id = active_result.get("new_plan_id")

        task_states = frame.get("task_states", [])
        completed_tasks = [
            task.get("task_id")
            for task in task_states
            if isinstance(task, dict) and str(task.get("status", "")).lower() == "completed"
        ]
        failed_tasks = [
            task.get("task_id")
            for task in task_states
            if isinstance(task, dict) and str(task.get("status", "")).lower() == "failed"
        ]
        task_details = {
            str(task.get("task_id")): _normalize_task_state(task)
            for task in task_states
            if isinstance(task, dict) and task.get("task_id")
        }
        completed_set = {str(task) for task in completed_tasks if task}
        failed_set = {str(task) for task in failed_tasks if task}
        newly_completed = sorted(completed_set - previous_completed)
        newly_failed = sorted(failed_set - previous_failed)

        robots = []
        for robot in frame.get("robot_states", []):
            if not isinstance(robot, dict):
                continue
            position = robot.get("position", {})
            position = position if isinstance(position, dict) else {}
            task_id = robot.get("current_task_id")
            task_detail = task_details.get(str(task_id), {}) if task_id else {}
            robots.append(
                {
                    "robot_id": robot.get("robot_id"),
                    "x": position.get("x"),
                    "y": position.get("y"),
                    "status": robot.get("status"),
                    "task_id": task_id,
                    "battery": robot.get("battery"),
                    "blocked": bool(robot.get("blocked", False)),
                    "fault_reason": robot.get("fault_reason"),
                    "current_path_index": robot.get("current_path_index"),
                    "completed_path_steps": robot.get("completed_path_steps"),
                    "task_phase": robot.get("task_phase") or task_detail.get("phase") or _robot_phase(robot, task_detail),
                    "next_target": robot.get("next_target") or task_detail.get("next_target"),
                    "task_replanned": bool(task_detail.get("replanned", False)),
                }
            )

        normalized_frame = {
                "time_step": time_step,
                "plan_id": frame.get("plan_id") or current_plan_id,
                "proposed_plan_id": active_result.get("new_plan_id") if isinstance(active_result, dict) else None,
                "robots": robots,
                "task_states": list(task_details.values()),
                "active_events": frame.get("active_events", []) if isinstance(frame.get("active_events", []), list) else [],
                "completed_tasks": [task for task in completed_tasks if task],
                "failed_tasks": [task for task in failed_tasks if task],
                "newly_completed_tasks": newly_completed,
                "newly_failed_tasks": newly_failed,
                "replan_triggered": active_trigger is not None,
                "active_replan_trigger": active_trigger,
                "active_replan_result": active_result,
                "conflicts": frame.get("conflicts", []) if isinstance(frame.get("conflicts", []), list) else [],
                "metrics": frame.get("metrics", {}) if isinstance(frame.get("metrics", {}), dict) else {},
                "notes": frame.get("notes", []) if isinstance(frame.get("notes", []), list) else [],
            }
        normalized_frame["completion_rate"] = len(completed_set) / max(len(task_details), 1)
        normalized_frame["narrative"] = _frame_narrative(normalized_frame)
        normalized.append(normalized_frame)
        previous_completed = completed_set
        previous_failed = failed_set
    return normalized


def _normalize_task_state(task: dict[str, Any]) -> dict[str, Any]:
    phase = str(task.get("phase") or "")
    if not phase:
        status = str(task.get("status", "")).lower()
        if status == "completed" or task.get("delivery_done"):
            phase = "completed"
        elif status == "failed":
            phase = "failed"
        elif task.get("pickup_done"):
            phase = "to_delivery"
        elif status == "running":
            phase = "to_pickup"
        else:
            phase = "pending"
    pickup = task.get("pickup_location") if isinstance(task.get("pickup_location"), dict) else None
    delivery = task.get("delivery_location") if isinstance(task.get("delivery_location"), dict) else None
    return {
        **task,
        "phase": phase,
        "next_target": delivery if phase == "to_delivery" else pickup if phase == "to_pickup" else None,
    }


def _robot_phase(robot: dict[str, Any], task: dict[str, Any]) -> str:
    status = str(robot.get("status", "")).lower()
    if robot.get("blocked") or status == "fault":
        return "fault"
    if status == "charging":
        return "charging"
    if task:
        return str(task.get("phase") or "executing")
    if status == "idle":
        return "idle"
    return "waiting"


def _frame_narrative(frame: dict[str, Any]) -> str:
    time_step = frame.get("time_step", 0)
    events = frame.get("active_events", [])
    if events:
        event_names = "、".join(_event_name(item.get("event_type")) for item in events if isinstance(item, dict))
        suffix = "，系统已触发重规划。" if frame.get("replan_triggered") else "。"
        return f"时间步 {time_step}：发生{event_names}{suffix}"
    if frame.get("newly_failed_tasks"):
        return f"时间步 {time_step}：任务 {', '.join(frame['newly_failed_tasks'])} 执行失败，系统保留失败原因等待处理。"
    if frame.get("newly_completed_tasks"):
        completed = "、".join(frame["newly_completed_tasks"])
        if frame.get("completion_rate", 0) >= 1.0:
            return f"时间步 {time_step}：任务 {completed} 完成，本轮已进入任务收尾完成状态。"
        return f"时间步 {time_step}：任务 {completed} 已完成，机器人继续执行剩余任务。"
    active = [robot for robot in frame.get("robots", []) if robot.get("task_id")]
    if active:
        descriptions = []
        for robot in active[:3]:
            phase = _phase_label(robot.get("task_phase"))
            descriptions.append(f"{_short_robot(robot.get('robot_id'))} 正{phase}（{robot.get('task_id')}）")
        return f"时间步 {time_step}：" + "；".join(descriptions) + "。"
    return f"时间步 {time_step}：当前机器人处于空闲或等待状态。"


def _phase_label(value: Any) -> str:
    return {
        "to_pickup": "前往取货点",
        "to_delivery": "将货物送往交付点",
        "charging": "充电",
        "fault": "故障等待处理",
        "waiting": "等待",
        "idle": "空闲",
        "completed": "已完成任务",
        "failed": "任务失败",
        "pending": "等待执行",
    }.get(str(value), "执行任务")


def _event_name(value: Any) -> str:
    return {
        "robot_fault": "机器人故障",
        "aisle_blocked": "通道堵塞",
        "urgent_order_inserted": "紧急插单",
        "charger_occupied": "充电桩占用",
        "battery_drop": "电量异常下降",
    }.get(str(value).lower(), str(value or "异常事件"))


def _short_robot(value: Any) -> str:
    text = str(value or "robot")
    digits = "".join(char for char in text if char.isdigit())
    return f"R{digits[-3:].zfill(3)}" if digits else text


def parse_a2a_messages(content: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Parse A2A messages from an artifact."""

    data = parse_schedule_artifact(content)
    messages = _extract_nested_list(data, ["messages", "a2a_messages"])
    return [item for item in messages if isinstance(item, dict)]


def parse_a2a_opinions(content: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Parse A2A opinions from an artifact."""

    data = parse_schedule_artifact(content)
    opinions = _extract_nested_list(data, ["opinions", "a2a_opinions"])
    return [item for item in opinions if isinstance(item, dict)]


def describe_a2a_parse_issue(content: dict[str, Any] | list[Any] | None) -> dict[str, Any]:
    """Return diagnostics for an A2A artifact that did not parse into rows."""

    data = parse_schedule_artifact(content or {})
    if isinstance(data, list):
        return {"top_level_type": "list", "item_count": len(data), "reason": "顶层 list 为空" if not data else "list 未包含可展示项"}
    if isinstance(data, dict):
        nested = data.get("data")
        return {
            "top_level_type": "dict",
            "top_level_keys": list(data.keys())[:20],
            "data_keys": list(nested.keys())[:20] if isinstance(nested, dict) else [],
            "reason": "未找到 opinions/a2a_opinions/messages 字段，或字段不是 list",
        }
    return {"top_level_type": type(data).__name__, "reason": "不支持的 A2A artifact 格式"}


def _replan_results_by_time(results: Any, triggers_by_time: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    if not isinstance(results, list):
        return {}
    by_reason = {
        str(trigger.get("reason")): time_step
        for time_step, trigger in triggers_by_time.items()
        if isinstance(trigger, dict) and trigger.get("reason")
    }
    by_event = {
        str(trigger.get("event_id")): time_step
        for time_step, trigger in triggers_by_time.items()
        if isinstance(trigger, dict) and trigger.get("event_id")
    }
    mapped: dict[int, dict[str, Any]] = {}
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            continue
        metadata = result.get("metadata", {}) if isinstance(result.get("metadata"), dict) else {}
        time_step = _safe_int(metadata.get("time_step"))
        if time_step is None and metadata.get("event_id") is not None:
            time_step = by_event.get(str(metadata.get("event_id")))
        if time_step is None and result.get("reason") is not None:
            time_step = by_reason.get(str(result.get("reason")))
        if time_step is None and index < len(triggers_by_time):
            time_step = sorted(triggers_by_time)[index]
        if time_step is not None:
            mapped[time_step] = result
    return mapped


def _safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_nested_list(data: Any, keys: list[str]) -> list[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []
    for key in keys:
        value = data.get(key)
        if isinstance(value, list):
            return value
    nested = data.get("data")
    if isinstance(nested, dict):
        for key in keys:
            value = nested.get(key)
            if isinstance(value, list):
                return value
    content = data.get("content")
    if isinstance(content, dict):
        return _extract_nested_list(content, keys)
    if isinstance(content, list):
        return content
    return []


def parse_graph_trace(content: dict[str, Any]) -> dict[str, Any]:
    """Parse a LangGraph trace artifact."""

    data = parse_schedule_artifact(content)
    if not isinstance(data, dict):
        data = {}
    return {
        "graph_events": data.get("graph_events", []),
        "errors": data.get("errors", []),
        "warnings": data.get("warnings", []),
        "best_plan_id": data.get("best_plan_id"),
        "judge_decision": data.get("judge_decision", {}),
    }


def parse_report_markdown(content: dict[str, Any] | str) -> str:
    """Return markdown text from artifact content."""

    if isinstance(content, str):
        return content
    data = _data(content)
    if isinstance(data, dict):
        value = data.get("content", "")
        return value if isinstance(value, str) else ""
    return ""
