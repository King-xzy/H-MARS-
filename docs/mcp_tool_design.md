# MCP Tool Design

## 1. MCP 工具层在 H-MARS 中的位置

MCP 风格工具层位于“大模型多智能体协作博弈层”和“机器人调度计算层”之间。它把 WarehouseRepository、WESService、TaskAllocator、PathPlanningService、TrafficService、ChargingService 和 GameScoringService 封装成稳定工具接口，为后续 Agent、LangGraph、API 和审计系统提供统一入口。

## 2. 为什么 Agent 不能直接调用底层算法函数

Agent 如果直接调用底层类，会缺少 schema、错误边界、调用日志和输入输出约束。工具层将每次调用转换为可追踪的 `ToolOutput` 和 `ToolCallLog`，让后续 JudgeAgent 能复盘“谁调用了什么、输入摘要是什么、输出是否成功、失败原因是什么”。

## 3. BaseTool 设计

`BaseTool` 提供 `get_schema()` 和 `run()`。子类只实现 `_run()`。`run()` 统一处理耗时统计、异常捕获、`ToolOutput` 包装和 JSONable 转换，避免 workflow 或 Agent 因单个算法异常直接崩溃。

## 4. ToolRegistry 设计

`ToolRegistry` 负责注册、注销、发现、查询 schema、运行工具和保存日志。工具名必须唯一，未注册工具会返回 `success=False` 的结构化错误。Registry 不是全局单例，后续可以按场景创建不同工具集合。

## 5. ToolInput / ToolOutput / ToolCallLog

`ToolSchema` 描述工具名称、描述、输入 schema、输出 schema、版本和标签。`ToolInput` 用于后续标准化请求。`ToolOutput` 记录成功状态、结果、错误、metadata、request_id 和 timestamp。`ToolCallLog` 存储调用摘要、输出摘要、成功状态、错误信息和耗时。

## 6. WarehouseStateTool

`warehouse_state_tool` 调用 `WarehouseRepository` 加载 `WarehouseState`，可选择只返回 summary，或同时返回完整 state。它还返回数据校验消息，供后续工具链和 Agent 使用。

## 7. WESTool

`wes_tool` 从 `WarehouseState` 生成 `Task` 和 `TaskWave`，复用 `WESService`，可选保存 WES 结果。它不重写订单转任务和波次逻辑。

## 8. TaskAllocatorTool

`task_allocator_tool` 接收 waves、robots 和 warehouse_map，调用 `TaskAllocator` 生成多个 MRTA 候选 `SchedulePlan`。waves 为空时仍返回成功结果，并通过 metadata 提示 warning。

## 9. PathPlannerTool

`path_planner_tool` 接收候选 plans、robots、tasks 和 warehouse_map，调用 `PathPlanningService` 执行 MAPF 路径规划，将 `RobotPath` 写回 assignments。

## 10. TrafficAnalysisTool

`traffic_analysis_tool` 调用 `TrafficService`，在带路径的 `SchedulePlan` 上执行冲突检测、拥堵分析、死锁风险和通行权建议，并写入 plan metrics、violations 和 explanation。

## 11. ChargingSchedulerTool

`charging_scheduler_tool` 调用 `ChargingService`，分析电量消耗、低电量风险、充电优先级、充电排队和机会充电建议。

## 12. GameScoringTool

`game_scoring_tool` 调用 `GameScoringService`，对多个分析后的候选方案进行综合评分、排序、Pareto 分析和 Nash-like balance 近似分析，并输出 best plan 与评分证据。

## 13. ToolChainRunner

`ToolChainRunner` 只通过 `registry.run_tool()` 串联完整链路：WarehouseStateTool -> WESTool -> TaskAllocatorTool -> PathPlannerTool -> TrafficAnalysisTool -> ChargingSchedulerTool -> GameScoringTool。它限制进入深度评估的 top-k 候选方案，保存工具日志，并返回 best plan、summary、saved_paths 和失败步骤信息。

## 14. 接入后续 A2A

A2A 消息可以引用 tool_name、request_id、ToolOutput 和 ToolCallLog。当 DispatcherAgent、TrafficSafetyAgent、ChargingResourceAgent 或 JudgeAgent 交换意见时，可以把工具调用证据作为 AgentOpinion 的 evidence。

## 15. 接入后续 LangGraph ToolNode

当前工具已经具备字典 payload 输入、schema 元数据、JSONable 输出和结构化错误。后续可以把每个 `BaseTool.run()` 包装成 LangGraph ToolNode，或将 `ToolRegistry.run_tool()` 作为统一 ToolNode 调度器。

## 16. 服务各类 Agent

DispatcherAgent 可以调用完整工具链生成候选调度方案。TrafficSafetyAgent 可以调用 `traffic_analysis_tool` 核查交通安全。ChargingResourceAgent 可以调用 `charging_scheduler_tool` 评估能源和充电资源。JudgeAgent 可以调用 `game_scoring_tool` 获取综合裁决证据。
