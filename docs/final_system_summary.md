# H-MARS Final System Summary

## 1. H-MARS 是什么

H-MARS 是基于混合智能体的智能仓储多机器人协作调度与资源博弈平台。

## 2. 为什么选择智能仓储

智能仓储天然包含订单优先级、机器人资源、路径冲突、交通管制、电量充电、异常重规划和业务规则合规等复杂问题，适合展示传统优化算法与大模型智能体的协同价值。

## 3. 系统解决的问题

系统解决从订单到任务、任务到机器人、机器人到路径、路径到交通安全、计划到仿真执行、异常到动态重规划的完整闭环。

## 4. 六层架构

1. 数据与仓储业务规则层
2. WES 任务波次层
3. MRTA 与路径规划算法层
4. MCP 工具封装层
5. 大模型多智能体协作博弈层
6. 仿真执行、可视化监控与报告分析层

## 5. 完整运行闭环

数据加载 -> WES -> MRTA -> MAPF -> Traffic -> Charging -> RuleRAG -> GameScoring -> MCP -> A2A -> LLM -> LangGraph -> Simulation -> Replanning -> FastAPI -> Streamlit。

## 6. 传统算法模块

传统算法负责可计算、可复现、可验证的核心能力：任务波次、任务分配、A*、Time-Expanded A*、Prioritized MAPF、CBS、RHCR、冲突检测、电量模型和博弈评分。

## 7. 大模型 Agent 模块

大模型 Agent 负责解释、协作、证据聚合和最终裁决。没有真实 API 时使用 MockLLM fallback，仍能完整跑通链路。

## 8. MCP 工具层

MCP ToolRegistry 将仓库状态、WES、MRTA、路径规划、交通分析、充电调度、RuleRAG 和 GameScoring 封装为统一工具。

## 9. A2A 消息层

A2A MessageBus 用结构化 AgentMessage 和 AgentOpinion 保存多智能体协作证据。

## 10. RuleRAG 规则层

RuleRAG 从 rules.md 加载规则，检索相关规则，检测违规并为 JudgeAgent 和 ReportAgent 提供可追踪证据。

## 11. LangGraph 多智能体编排

LangGraph 组织 DispatcherAgent、OrderPriorityAgent、RobotResourceAgent、TrafficSafetyAgent、ChargingResourceAgent、RuleRAGAgent、JudgeAgent 和 ReportAgent。

## 12. 仿真与重规划

SimulationService 按时间步执行 best_plan，注入机器人故障、通道堵塞、紧急插单、充电桩占用和电量异常下降，并触发 ReplanService。

## 13. FastAPI

FastAPI 将调度、仿真、full-run、runs、artifacts 和 health check 暴露给前端或外部系统。

## 14. Streamlit

Streamlit 看板提供 Overview、Warehouse、Run H-MARS、Simulation、Agents、Reports 和 Artifacts 页面。

## 15. 当前成果

项目已完成从算法内核到 Agent 编排、从 CLI 到 API、从仿真到可视化的工程闭环。

## 16. 可演示场景

演示时可先展示仓库摘要，再一键 full-run，随后展示 Agent 意见、Judge 决策、仿真轨迹、异常重规划和 Markdown 报告。

## 17. 后续论文方向

可围绕混合智能体调度、规则约束 RAG、A2A 多智能体证据、异常重规划、资源博弈和仿真评估展开论文实验。
# 全 Agent 真实大模型 API 接入成果

最新补丁后，LangGraph 中 8 个 Agent 全部接入统一 LLMClient。真实 API 配置完整时，Agent 使用 `OpenAICompatibleLLMClient`；无 API 时使用显式 `mock_fallback`。workflow、FastAPI metadata、A2A opinion metadata 和 Streamlit Agents 页面都会展示每个 Agent 的 LLM 来源。
