# H-MARS Demo Guide

## 1. 演示前准备

确认依赖已安装：

```powershell
pip install -r requirements.txt
```

## 2. 启动 FastAPI

```powershell
$env:PYTHONPATH="src"
uvicorn hmars.api.app:app --reload
```

## 3. 启动 Streamlit

```powershell
$env:PYTHONPATH="src"
streamlit run src/hmars/dashboard/app.py
```

## 4. 打开 Dashboard

浏览器访问 `http://localhost:8501`。

## 5. 查看 Overview

说明系统不是单点 Demo，而是从算法、Agent、仿真到可视化的完整平台。

## 6. 查看 Warehouse

展示订单、机器人、充电桩、事件和仓库摘要。

## 7. 点击 Run H-MARS

点击“一键运行 H-MARS”，触发 `/api/v1/full-run`。

## 8. 查看 best plan

讲解 best plan、score、规则合规、交通安全和能源风险。

## 9. 查看 Agents

展示 Dispatcher、TrafficSafety、ChargingResource、RuleRAG、Judge 等 Agent 的结构化意见。

## 10. 查看 Simulation

展示机器人轨迹、异常事件和重规划结果。

## 11. 查看 Reports

展示 dispatch_report 和 simulation_report。

## 12. 查看 Artifacts

说明所有结果都可追踪保存，支持复盘和实验对比。

## 13. 如何讲解 MCP / A2A / RAG / LangGraph

MCP 是工具封装，A2A 是 Agent 协作证据，RAG 是业务规则检索与合规检测，LangGraph 是多智能体流程编排。

## 14. 如果后端未启动怎么办

Dashboard 会提示连接失败，按页面提示启动 FastAPI 即可。

## 15. 如果没有真实 LLM API 怎么讲

系统使用 MockLLM fallback，保证离线演示；配置真实 API 后 JudgeAgent 和 ReportAgent 可调用真实模型。

## 16. 演示话术建议

强调 H-MARS 是混合智能体系统：传统算法负责硬约束和可复现计算，大模型 Agent 负责解释、协作、裁决和报告。
# 全 Agent LLM 来源演示

在 CLI workflow 输出中展示 `Agent LLM Sources`。在 Streamlit Run H-MARS 或 Agents 页面展示每个 Agent 的 LLM Source。如果没有真实 API，说明当前为 `mock_fallback` 离线演示；如果配置了真实 API，说明 8 个 Agent 都通过统一 LLMClient 接入真实大模型。
