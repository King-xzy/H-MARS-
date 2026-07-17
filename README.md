# H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台

H-MARS 是一个面向智能仓储场景的混合智能体调度平台。它不是纯大模型 Demo，也不是纯传统算法实验，而是把 WES、MRTA、MAPF、交通管制、电量充电、Rule RAG、MCP、A2A、LangGraph、仿真重规划、FastAPI 和 Streamlit 组合成可运行、可解释、可演示的完整系统。

一句话介绍：H-MARS 用传统算法负责硬约束和可复现优化，用大模型 Agent 负责解释、协作、裁决和报告，用仿真与可视化完成最终闭环。

## 系统架构

完整链路：

```text
数据加载
-> WES 任务波次
-> MRTA 多机器人任务分配
-> MAPF 路径规划
-> 交通与能源分析
-> RuleRAG 规则合规
-> GameScoring 多目标评分
-> MCP ToolRegistry
-> A2A Agent opinions
-> LLM / MockLLM 解释
-> LangGraph 多智能体编排
-> 仿真执行与动态重规划
-> FastAPI 后端
-> Streamlit 可视化看板
-> Monitoring / Metrics / Reports / Experiments
```

## 模块完成情况

- 分模块 1：项目结构、核心数据模型、样例仓库数据与基础加载闭环
- 分模块 2：WES 任务波次生成与订单转任务
- 分模块 3：MRTA 多机器人任务分配、拍卖算法与 OR-Tools 约束优化
- 分模块 4：A*、Time-Expanded A*、Prioritized MAPF、CBS 与 RHCR 路径规划
- 分模块 5：冲突检测、交通管制、预约表扩展、拥堵价格与死锁风险
- 分模块 6：电量模型、充电调度、机会充电与充电资源博弈
- 分模块 7：博弈评分与多候选方案综合比较
- 分模块 8：MCP ToolRegistry 与算法工具封装
- 分模块 9：A2A 消息协议、AgentOpinion 与结构化协作证据
- 分模块 10：RAG 规则检索与规则违反检测
- 分模块 11：LLMClient、Prompt、MockLLM 与真实 API 适配
- 分模块 12：LangGraph 多智能体编排、真实 LLM Agent 与混合智能体调度闭环
- 分模块 13：仿真执行、异常注入与动态重规划闭环
- 分模块 14：FastAPI 后端接口、运行任务管理与结果查询服务
- 分模块 15：Streamlit 可视化监控看板、调度运行面板与仿真结果展示
- 分模块 16：日志、指标、报告、实验对比、演示脚本与最终验收打磨

## 技术栈

- Python 3.10+
- Pydantic
- pandas / numpy
- networkx
- requests
- LangGraph / langchain-core
- FastAPI / Uvicorn
- Streamlit / Plotly
- pytest

## 传统算法模块

传统算法负责仓储调度中的确定性计算：

- WES：订单到任务、任务波次
- MRTA：最近贪心、拍卖分配、OR-Tools fallback
- MAPF：A*、Time-Expanded A*、Prioritized MAPF、CBS、RHCR
- Traffic：冲突检测、窄通道、拥堵价格、死锁风险
- Energy：电量模型、充电调度、机会充电
- GameScoring：多目标评分、Pareto、负载均衡

## 大模型智能体模块

大模型相关能力不直接替代算法，而是负责解释和协作：

- LLMClient：统一真实 API 和 MockLLM
- PromptManager：集中管理 Agent prompt
- AgentLLMService：生成 Judge decision 和报告摘要
- LangGraph：组织 Dispatcher、TrafficSafety、ChargingResource、RuleRAG、Judge、Report 等 Agent

没有真实 API 时，系统会使用 MockLLM fallback，仍然能完整跑通 CLI、API、Dashboard 和仿真链路。配置真实 API 后，JudgeAgent 和 ReportAgent 可以调用真实 OpenAI-compatible 模型。

## MCP / A2A / RAG / LangGraph

- MCP：把已有算法封装成统一 ToolRegistry，Agent 不直接调用底层算法。
- A2A：保存 AgentOpinion 和 AgentMessage，让协作证据结构化、可追踪。
- RAG：从 `data/sample/rules.md` 检索仓储规则，检测规则违反。
- LangGraph：把多 Agent 节点组织成可执行编排图。

## 目录结构

```text
src/hmars/
  core/             核心模型与枚举
  data/             数据加载与仓库 Repository
  wes/              任务波次与订单转任务
  algorithms/       MRTA、MAPF、Traffic、Charging、GameScoring
  mcp_tools/        MCP ToolRegistry 与工具封装
  a2a/              A2A 消息与 AgentOpinion
  rag/              Rule RAG 与规则检测
  llm/              LLMClient、MockLLM、Prompt
  agents/           LangGraph Agent
  orchestration/    Workflow 与 LangGraph Runner
  simulation/       仿真执行与动态重规划
  api/              FastAPI 后端
  dashboard/        Streamlit 看板
  monitoring/       日志、指标、实验、验收
scripts/            演示、实验、验收脚本
docs/               设计文档、演示指南、排错文档
outputs/            reports、schedules、traces、logs、metrics
```

## 安装依赖

```powershell
pip install -r requirements.txt
```

## 运行 CLI workflow

```powershell
$env:PYTHONPATH="src"
python -m hmars.orchestration.workflow
```

或：

```powershell
$env:PYTHONPATH="src"
python scripts/run_cli_workflow.py
```

## 启动 FastAPI

```powershell
$env:PYTHONPATH="src"
uvicorn hmars.api.app:app --reload
```

访问：

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/api/v1/warehouse/summary`
- `http://127.0.0.1:8000/api/v1/tools`

## 启动 Streamlit

先启动 FastAPI，再启动 Dashboard：

```powershell
$env:PYTHONPATH="src"
streamlit run src/hmars/dashboard/app.py
```

访问：

- `http://localhost:8501`

Dashboard 页面包括 Overview、Warehouse、Run H-MARS、Simulation、Agents、Reports、Artifacts。

## 配置真实 LLM API

```powershell
$env:HMARS_LLM_API_KEY="你的API密钥"
$env:HMARS_LLM_BASE_URL="你的API地址"
$env:HMARS_LLM_MODEL="你的模型名称"
$env:PYTHONPATH="src"
python -m hmars.orchestration.workflow
```

如果不配置真实 API，系统会显示 `mock_fallback=True`，并使用 MockLLM 离线运行。

## 运行测试

```powershell
pytest
```

## 运行最终验收

```powershell
$env:PYTHONPATH="src"
python scripts/validate_project.py
```

验收结果保存到：

```text
outputs/metrics/final_validation_*.json
```

## 运行完整演示准备

```powershell
$env:PYTHONPATH="src"
python scripts/run_full_demo.py
```

该脚本会运行健康检查、CLI workflow、artifact index 和最终验收，并提示 API / Dashboard 启动命令。

## 运行实验对比

```powershell
$env:PYTHONPATH="src"
python scripts/run_experiment_comparison.py
```

输出：

- `outputs/metrics/experiment_*.json`
- `outputs/reports/experiment_comparison_*.md`

当前实验对比是轻量工程版，会记录策略名并复用默认 LangGraph 流程；后续可扩展为真正注入不同 allocator / planner 策略。

## 输出文件说明

- `outputs/schedules/`：调度和仿真 JSON
- `outputs/reports/`：调度报告、仿真报告、实验对比报告
- `outputs/agent_traces/`：LangGraph、A2A、LLM trace
- `outputs/logs/`：运行日志
- `outputs/metrics/`：artifact index、实验结果、最终验收结果

## 老师汇报建议

建议演示顺序：

1. 讲项目定位：混合智能体，不是纯 LLM，也不是纯算法。
2. 讲六层架构和完整闭环。
3. 打开 Streamlit Overview。
4. 展示 Warehouse 数据摘要。
5. 点击 Run H-MARS。
6. 展示 JudgeAgent 决策和 Agent opinions。
7. 展示 Simulation 轨迹、异常事件和重规划。
8. 展示 Reports 和 Artifacts，说明结果可追踪。
9. 展示 final validation 和 experiment comparison。

## 后续扩展方向

- 数据库持久化 run records 和 artifacts
- WebSocket / SSE 实时推送仿真帧
- 更多仓库场景和大规模实验
- 更深入的真实 LLM Agent 推理
- 策略级实验注入与论文图表导出
- 与真实 WMS/WES/机器人仿真器对接
# 全 Agent 真实大模型 API 接入补丁说明

当前 LangGraph 中 8 个 Agent 都会通过统一链路调用 LLM：

```text
LLMClientFactory
-> OpenAICompatibleLLMClient 或 MockLLMClient
-> AgentLLMService
-> PromptManager
-> BaseAgent.call_llm()
```

接入 Agent 包括 DispatcherAgent、OrderPriorityAgent、RobotResourceAgent、TrafficSafetyAgent、ChargingResourceAgent、RuleRAGAgent、JudgeAgent 和 ReportAgent。算法模块不会直接调用真实 API，WES、MRTA、MAPF、Traffic、Charging、RuleRAG 检测和 GameScoring 仍保持确定性计算；LLM Agent 负责解释、证据聚合、建议、裁决和报告。

配置真实 API：

```powershell
$env:HMARS_LLM_API_KEY="你的API密钥"
$env:HMARS_LLM_BASE_URL="你的API地址"
$env:HMARS_LLM_MODEL="你的模型名称"
$env:PYTHONPATH="src"
python -m hmars.orchestration.workflow
```

如果三个环境变量完整，系统优先使用 `openai_compatible`。如果缺失且允许 fallback，则所有 Agent 使用显式 `mock_fallback`，不会静默伪装真实 API。

workflow、FastAPI `/api/v1/full-run` 和 Streamlit Agents 页面都会展示 `agent_llm_sources`、`all_agents_using_real_api` 和 `mock_fallback_agents`。
