# Streamlit Dashboard Design

## 1. Streamlit 在 H-MARS 中的位置

Streamlit 看板属于 H-MARS 六层架构中的“可视化监控与报告分析层”的前端部分。它不直接调用 WES、MRTA、MAPF、LangGraph 或 Simulation 底层服务，而是通过 FastAPI 后端读取运行结果和输出 artifacts。

## 2. 为什么需要可视化看板

CLI 和 API 适合开发与系统集成，老师汇报和项目演示则需要更直观的界面。Streamlit 看板提供项目状态、仓库摘要、一键运行、Agent 协作、仿真轨迹、重规划 timeline、报告和 artifact 浏览。

## 3. dashboard 目录结构

`src/hmars/dashboard/` 包含：

- `app.py`：Streamlit 主入口
- `config.py`：DashboardConfig
- `api_client.py`：FastAPI client
- `session_state.py`：session state 封装
- `data_adapters.py`：API/artifact 数据适配
- `charts.py`：Plotly 图表
- `layout.py`：通用 UI helper
- `components/`：可复用组件
- `pages/`：页面组织层

## 4. API client

`HmarsApiClient` 使用 requests 调用 FastAPI 接口，统一返回 `{success, data, error}`。后端未启动时不会让页面崩溃，而是返回适合展示的错误信息。

## 5. session_state

`session_state.py` 集中管理 `last_full_run_result`、`selected_artifact` 和 `api_base_url`，避免各页面散乱写 key。

## 6. Overview 页面

Overview 显示后端连接状态、模块完成情况和最近 run records。后端未启动时展示启动命令提示。

## 7. Warehouse 页面

Warehouse 页面通过 `/api/v1/warehouse/summary` 显示订单数、机器人数、充电桩数、事件数等摘要，并用 Plotly 显示地图占位或后续完整地图 artifact。

## 8. Run H-MARS 页面

Run 页面提供 user_goal、data_dir、是否运行仿真、是否使用真实 LLM、仿真结束时间等控制项，点击后调用 `/api/v1/full-run`。

## 9. Simulation 页面

Simulation 页面读取 `outputs/schedules` 中的 simulation result artifact，展示机器人轨迹、异常事件、重规划触发和结果。

## 10. Agents 页面

Agents 页面读取 A2A opinions/messages artifact，展示各 Agent 的 position、evidence 和 JudgeAgent / RuleRAGAgent 重点意见。

## 11. Reports 页面

Reports 页面列出 markdown 报告，默认打开最新报告，并支持下载。

## 12. Artifacts 页面

Artifacts 页面浏览 schedules、reports、traces、logs、metrics。JSON 用结构化视图，Markdown 用 markdown 渲染，日志和文本用纯文本显示。

## 13. Plotly 图表

`charts.py` 提供仓库地图、机器人轨迹、指标柱状图、Agent opinion 统计和重规划 timeline。所有图表函数都能处理空数据。

## 14. 后端未启动的降级提示

看板不会在 import 时发请求。页面渲染时若 FastAPI 不可用，API client 返回 `success=False`，页面展示启动后端的提示。

## 15. 后续如何接入实时刷新和 WebSocket

当前模块使用 HTTP 查询。后续可以在 FastAPI 增加 WebSocket 或 Server-Sent Events，将 run events、simulation frames 和 agent messages 推送到 Streamlit 或其他前端。
