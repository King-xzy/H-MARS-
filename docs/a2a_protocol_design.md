# A2A Protocol Design

## 1. A2A 在 H-MARS 中的位置

A2A 层位于大模型多智能体协作博弈层。它承接 MCP 工具链、调度方案、交通安全、电量充电和博弈评分结果，把这些算法证据转换为多个 Agent 可交换、可验证、可保存的结构化消息。

## 2. 为什么多 Agent 不能随便自然语言聊天

自然语言讨论难以稳定解析，也不方便审计。H-MARS 的 Agent 协作必须能说明消息类型、立场、方案 id、证据来源、置信度和建议动作。A2A 消息让后续 LangGraph 和 JudgeAgent 可以按字段做聚合，而不是依赖脆弱文本解析。

## 3. AgentCard

`AgentCard` 描述 agent_name、role、description、capabilities、version 和 metadata。它用于本地协议注册和路由校验。

## 4. AgentCapability

`AgentCapability` 描述 Agent 能处理的输入、输出、可调用工具和补充元数据。后续可用于 LangGraph 动态选择节点能力。

## 5. EvidenceReference

`EvidenceReference` 是轻量证据引用，支持 tool_output、tool_call_log、schedule_plan、game_score、traffic_analysis、charging_analysis、rule_retrieval、human_input 和 system 等来源。它只保存核心摘要，不把大对象完整塞进消息。

## 6. AgentMessage

`AgentMessage` 包含 message_id、thread_id、from_agent、to_agent、role、message_type、intent、payload、evidence、confidence、timestamp、parent_message_id 和 metadata。

## 7. A2AMessagePayload

Payload 保存 objective、plan_id、position、reason、recommendation、metrics、risks、strengths、weaknesses、action_items 和 metadata。position 支持 support、oppose、neutral、suggest、decide、report。

## 8. A2AAgentOpinion

`A2AAgentOpinion` 是 Agent 对某个 plan 或目标的结构化立场，包含 reason、recommendation、evidence、confidence、strengths、weaknesses 和 risks，方便 JudgeAgent 聚合。

## 9. A2AProtocol

`A2AProtocol` 注册 AgentCard，验证消息字段，检查置信度、reason、plan_id warning 和未知 Agent warning，并返回本地 route metadata。

## 10. A2AMessageBus

`A2AMessageBus` 是本地内存消息总线。publish 时先验证，合法消息进入消息列表，非法消息被拒收。总线支持按 thread、agent、message_type 查询，并输出统计摘要。

## 11. MessageThread

`MessageThread` 记录围绕一个 topic 或 plan 的消息集合。`MessageThreadManager` 可创建线程、追加消息和汇总 support、oppose、suggest、decision 与 evidence 数量。

## 12. OpinionBuilder

`OpinionBuilder` 从 `SchedulePlan.metrics` 和 game summary 构造 OrderPriorityAgent、TrafficSafetyAgent、ChargingResourceAgent、RobotResourceAgent 和 JudgeAgent 的意见，再转换为 AgentMessage。

## 13. 如何引用 MCP ToolOutput 作为证据

`evidence_from_tool_output` 会读取 ToolOutput 的 tool_name、success、error、metadata 和 result keys，生成 `source_type=tool_output` 的 EvidenceReference。这样 Agent 不需要携带完整工具输出，也能追踪证据来源。

## 14. 如何支持 TrafficSafetyAgent 反对方案

TrafficSafetyAgent 根据 `traffic_conflict_count`、`traffic_severity_score` 和 `deadlock_risk_count` 判断立场。冲突或死锁风险高时输出 `position=oppose`，message_type 为 objection。

## 15. 如何支持 ChargingResourceAgent 提出充电建议

ChargingResourceAgent 根据 `energy_risk_score`、`energy_low_battery_robot_count`、`energy_critical_robot_count` 和 `queue_for_charging_count` 判断风险。中等风险输出 suggest，严重风险输出 oppose。

## 16. 如何支持 JudgeAgent 裁决

JudgeAgent 使用 game summary 中的 best_plan_id、best_strategy 和 best_score，结合 best_plan metrics，输出 `position=decide` 的 decision message。

## 17. 本模块如何接入后续 RAG

后续 RAG 模块可把规则检索结果转换为 `source_type=rule_retrieval` 的 EvidenceReference，并由 RuleRAGAgent 发布 objection、support 或 report 消息。

## 18. 本模块如何接入后续 LangGraph

LangGraph 节点可以共享 `A2AMessageBus` 或 MessageThread 作为状态。每个 Agent 节点发布结构化 AgentMessage，JudgeAgent 节点读取所有消息和 evidence 后做最终裁决。
