"""Simulation markdown report builder."""

from __future__ import annotations

from hmars.simulation.schemas import SimulationRunResult


class SimulationReportBuilder:
    """Build readable simulation reports."""

    def build_report(self, result: SimulationRunResult) -> str:
        """Build a deterministic markdown report from simulation results."""

        metrics = result.metrics
        trigger_ids = {trigger.event_id for trigger in result.replan_triggers}
        result_reasons = {item.reason for item in result.replan_results}
        skipped = [item for item in result.replan_results if getattr(item, "skipped", False)]
        unresolved = [
            trigger
            for trigger in result.replan_triggers
            if not any(trigger.reason == reason for reason in result_reasons)
        ]
        same_plan_replans = [
            item for item in result.replan_results if item.old_plan_id and item.old_plan_id == item.new_plan_id
        ]
        low_battery = metrics.get("min_battery", metrics.get("minimum_battery", None))
        risks = []
        if metrics.get("failed_task_count", 0):
            risks.append("存在失败任务，需要复核执行路径或机器人状态。")
        if unresolved or skipped:
            risks.append("存在触发了重规划信号但未生成重规划结果的事件。")
        if same_plan_replans:
            risks.append("部分重规划复用了原方案 ID，建议后续生成版本化 replan plan_id。")
        if low_battery is not None and float(low_battery) < 20:
            risks.append(f"最低电量低于阈值：{low_battery}。")
        urgent_events = [event for event in result.injected_events if str(event.event_type).endswith("urgent_order_inserted")]
        runtime_task_ids = {
            task.task_id
            for frame in result.frames
            for task in frame.task_states
        }
        urgent_in_task_pool = any(
            any(task_id in runtime_task_ids for task_id in event.affected_task_ids)
            for event in urgent_events
        )
        if urgent_events and not urgent_in_task_pool:
            risks.append("紧急插单事件尚未进入 runtime task_states，后续需要增强 runtime task injection。")
        event_lines = "\n".join(
            f"- {event.event_id}: time={event.trigger_time}, type={event.event_type}, "
            f"robots={event.affected_robot_ids}, tasks={event.affected_task_ids}, applied={event.applied}"
            for event in result.injected_events
        ) or "- 无注入事件"
        replan_lines = "\n".join(
            f"- {item.replan_id}: success={item.success}, skipped={item.skipped}, old={item.old_plan_id}, "
            f"new={item.new_plan_id}, reason={item.reason}, skipped_reason={item.skipped_reason}, explanation={item.explanation}"
            for item in result.replan_results
        ) or "- 无重规划结果"
        unresolved_lines = "\n".join(
            f"- event_id={trigger.event_id}, time={trigger.time_step}, reason={trigger.reason}"
            for trigger in unresolved
        ) or "- 无"
        skipped_lines = "\n".join(
            f"- {item.replan_id}: event_id={item.metadata.get('event_id')}, skipped_reason={item.skipped_reason}, reason={item.reason}"
            for item in skipped
        ) or "- 无"
        risk_lines = "\n".join(f"- {risk}" for risk in risks) or "- 未发现关键执行风险"
        conclusion = "仿真完成，方案可进入演示复盘。" if not risks else "仿真发现执行风险，建议人工复核后再采用。"
        return (
            "# H-MARS 仿真报告\n\n"
            "## 仿真概览\n\n"
            f"- simulation_id: {result.simulation_id}\n"
            f"- initial_plan_id: {result.initial_plan_id}\n"
            f"- final_plan_id: {result.final_plan_id}\n"
            f"- 完成任务数: {metrics.get('completed_task_count', len(result.completed_tasks))}\n"
            f"- 失败任务数: {metrics.get('failed_task_count', len(result.failed_tasks))}\n"
            f"- 任务完成率: {metrics.get('completion_rate', 0)}\n"
            f"- 注入事件数: {len(result.injected_events)}\n"
            f"- 重规划触发数: {len(result.replan_triggers)}\n"
            f"- 重规划结果数: {len(result.replan_results)}\n\n"
            "## 注入事件列表\n\n"
            f"{event_lines}\n\n"
            "## 重规划结果\n\n"
            f"{replan_lines}\n\n"
            "## 未生成重规划结果的事件\n\n"
            f"{unresolved_lines}\n\n"
            "## 跳过的重规划\n\n"
            f"{skipped_lines}\n\n"
            "## 紧急插单任务池检查\n\n"
            f"- urgent_order_inserted 事件数: {len(urgent_events)}\n"
            f"- 是否进入 task_states: {urgent_in_task_pool}\n\n"
            "## 风险说明\n\n"
            f"{risk_lines}\n\n"
            "## 结论和建议\n\n"
            f"{conclusion}\n"
        )
