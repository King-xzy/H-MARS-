# LangGraph Agents Design

## 1. LangGraph 在 H-MARS 中的位置

LangGraph 位于大模型多智能体协作博弈层，负责把 MCP 工具链、A2A 消息、RuleRAG、GameScoring 和 LLM 解释组织成真正的多智能体调度闭环。

## 2. 为什么模块 12 才是真正的多智能体编排

前面模块提供工具、消息和 LLM 基础设施；模块 12 将 Dispatcher、专业 Agent、Judge 和 Report 放入 LangGraph 节点，使它们按结构化状态协作。

## 3. HMARSGraphState

`HMARSGraphState` 保存 run_id、user_goal、data_dir、best_plan、game_summary、rule_summary、A2A messages/opinions、judge_decision、report_markdown、tool_logs、llm_traces、graph_events、errors、warnings 和 metadata。

## 4. DispatcherAgent

DispatcherAgent 只通过 MCP ToolRegistry 和 ToolChainRunner 调用算法能力，不直接调用 WES、MRTA 或路径规划类。

## 5. OrderPriorityAgent

OrderPriorityAgent 读取 tasks 和 best_plan，生成订单优先级和公平性 opinion。

## 6. RobotResourceAgent

RobotResourceAgent 分析 assignment 分布和负载均衡，生成机器人资源 opinion。

## 7. TrafficSafetyAgent

TrafficSafetyAgent 读取 traffic metrics，冲突或死锁风险高时 oppose，否则 support。

## 8. ChargingResourceAgent

ChargingResourceAgent 读取 energy 和 charging metrics，给出充电资源 opinion。

## 9. RuleRAGAgent

RuleRAGAgent 读取 rule_violation_count、critical violations 和 compliance score，生成规则合规 opinion。

## 10. JudgeAgent

JudgeAgent 聚合 GameScoring summary、RuleRAG result、A2A opinions 和 LLM 输出，生成最终 decision。

## 11. ReportAgent

ReportAgent 调用 AgentLLMService 生成 markdown 报告，并保存到 `outputs/reports/`。

## 12. MCP ToolRegistry 如何接入

DispatcherAgent 通过 ToolChainRunner 调用默认 ToolRegistry，工具链包含 warehouse、WES、allocation、path、traffic、charging、rule_rag 和 game_scoring。

## 13. A2A MessageBus 如何接入

每个 Agent 的 opinion 通过 `publish_opinion` 转为 AgentMessage 并发布到 A2AMessageBus。

## 14. RuleRAG 如何接入

rule_rag_tool 在 game_scoring_tool 前运行，规则合规指标进入 best_plan.metrics，并被 RuleRAGAgent 和 JudgeAgent 使用。

## 15. LLMClientFactory 如何优先使用真实 API

Runner 检查 `HMARS_LLM_API_KEY`、`HMARS_LLM_BASE_URL` 和 `HMARS_LLM_MODEL`。配置完整时使用 OpenAICompatibleLLMClient，否则 fallback 到 MockLLM。

## 16. MockLLM fallback 的边界

MockLLM 仅用于离线验收和无 API 场景，workflow 明确输出 mock_fallback，不冒充真实 API。

## 17. LangGraph 节点流程

START -> dispatcher -> order_priority -> robot_resource -> traffic_safety -> charging_resource -> rule_rag -> judge -> report -> END。

## 18. graph trace

graph trace 保存 graph_events、节点顺序、errors/warnings、best_plan_id 和 judge_decision，不保存 API Key。

## 19. 后续如何接入仿真执行与异常重规划

后续仿真模块可读取 final_state.best_plan 和 judge_decision，执行仿真、注入异常，并将异常事件追加到 graph state 触发动态重规划。
# 全 Agent 真实 LLM 接入补丁

DispatcherAgent、OrderPriorityAgent、RobotResourceAgent、TrafficSafetyAgent、ChargingResourceAgent、RuleRAGAgent、JudgeAgent 和 ReportAgent 都通过 `BaseAgent.call_llm()` 调用统一 LLM 链路。

每个 Agent 会把分析写入 graph state：

- `dispatcher_llm_analysis`
- `order_priority_llm_analysis`
- `robot_resource_llm_analysis`
- `traffic_safety_llm_analysis`
- `charging_resource_llm_analysis`
- `rule_rag_llm_analysis`
- `judge_llm_analysis`
- `report_llm_analysis`

`agent_llm_sources` 记录每个 Agent 使用 `real_api` 还是 `mock_fallback`。A2A opinion metadata 记录 `llm_used`、`llm_provider`、`llm_model`、`llm_source` 和 `llm_success`。JudgeAgent 会聚合所有 specialist Agent 的 LLM analysis 后再生成最终裁决。
