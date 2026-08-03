# Simulation And Replanning Design

## 1. 仿真执行层在 H-MARS 中的位置

仿真执行层位于计划生成之后，负责验证 LangGraph 多智能体裁决出的 best_plan 在执行阶段是否能承受异常事件。

## 2. 为什么调度方案需要执行仿真

计划路径和评分只能说明静态可行性；真实仓储会出现机器人故障、通道堵塞、紧急插单、充电资源变化和电量异常下降。仿真层提供执行证据。

## 3. RuntimeRobotState

保存机器人运行时位置、电量、状态、当前任务、路径进度、blocked 和 fault_reason。

## 4. RuntimeTaskState

保存任务运行时状态、pickup/delivery 完成情况、开始/结束时间和延迟。

## 5. SimulationFrame

每个 time_step 的快照，包含机器人状态、任务状态、active_events、conflicts、metrics 和 notes。

## 6. EventInjector

按 trigger_time 返回未触发事件，并保证同一事件只触发一次。

## 7. EventHandler

处理事件并修改 runtime state，同时根据事件结果生成 ReplanTrigger。

## 8. ROBOT_FAULT

将目标机器人置为 FAULT 和 blocked，当前任务失败，并触发 critical replan。

## 9. AISLE_BLOCKED

记录 blocked cells，若计划路径经过堵塞区域则触发 replan。

## 10. URGENT_ORDER_INSERTED

紧急事件必须先由 SimulationService 校验库存、货架、事件 subtype 和目标设施，
物化为 RuntimeTaskState 后才允许触发 high replan。默认 subtype 为
`workstation_handoff`，任务语义与 WES 一致：货架取货后由 AMR 运送到工作站；
固定自动化负责最终交付。若采用 `direct_delivery`，事件必须显式声明 subtype
与合法 delivery point，不能将两种业务语义混用。

## 11. CHARGER_OCCUPIED

记录充电资源变化，生成中等强度重规划或 warning。

## 12. BATTERY_DROP

降低目标机器人电量，低于安全阈值时阻塞机器人并触发 replan。

## 13. ReplanTrigger

记录事件、时间、原因、影响机器人、影响任务和严重程度。

## 14. ReplanService

使用现有 MCP ToolChainRunner 重新生成计划，不复制 WES/MRTA/MAPF/Traffic/Charging/RuleRAG/GameScoring 逻辑。

## 15. SimulationMetrics

统计总时间步、完成率、重规划次数、事件数量、机器人电量、故障数量、执行距离和活跃/空闲机器人数量。

## 16. SimulationReport

生成 markdown 执行报告，包括任务完成、失败、重规划、异常事件、关键风险和后续建议。

## 17. 接入后续 FastAPI

FastAPI 可直接调用 SimulationService，返回 SimulationRunResult JSON 给前端或外部系统。

## 18. 接入后续 Streamlit 可视化

Streamlit 可读取 SimulationFrame timeline，绘制机器人轨迹、事件时间线、重规划点和任务状态变化。

## 19. 事件预注册与无效事件

研究数据集在规划前固定事件时间、目标、选择算法和 seed。规划链只接收删除
`events` 后的状态视图；完整事件仅在仿真时按 `trigger_time` 注入。通道阻塞若
没有命中任何未来路径，仍保留 event exposure，并明确标记为 ineffective，
不会为了提高重规划成功率而事后改选位置。
