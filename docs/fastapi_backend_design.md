# FastAPI Backend Design

## 1. FastAPI 在 H-MARS 中的位置

FastAPI 后端属于 H-MARS 六层架构中的“可视化监控与报告分析层”的服务端部分。它把前面模块形成的 LangGraph 调度、MCP 工具链、A2A 消息、RuleRAG、LLM 解释、仿真执行和动态重规划封装成稳定 HTTP 接口。

## 2. 为什么需要后端服务

命令行 workflow 适合研发和验收，但后续 Streamlit、Vue 或外部系统需要可调用的 JSON API。后端服务将运行触发、状态查询、结果读取和错误处理集中起来，避免前端直接耦合算法模块。

## 3. API app 结构

`src/hmars/api/app.py` 提供 `create_app()` 和 `app`。应用注册 CORS、统一错误处理和以下 route 模块：

- health
- warehouse
- tools
- scheduling
- simulation
- full_run
- runs
- artifacts

## 4. run_store

`InMemoryRunStore` 记录 API 触发的任务。`RunRecord` 包含 run_id、run_type、status、started_at、finished_at、error、result_summary、artifact_paths 和 metadata。

当前阶段使用线程锁保护的内存存储，不引入数据库。后续可以用相同接口替换为 SQLite、PostgreSQL 或 Redis。

## 5. artifact_service

`ArtifactService` 负责列出和读取输出文件。它只允许访问以下白名单目录：

- schedules -> `outputs/schedules/`
- reports -> `outputs/reports/`
- traces -> `outputs/agent_traces/`
- logs -> `outputs/logs/`
- metrics -> `outputs/metrics/`

服务会拒绝路径穿越，JSON 文件解析为 dict，Markdown、txt、log 文件作为字符串返回，超长文本会截断并在 metadata 中标记。

## 6. health routes

`GET /health` 返回基础健康检查。

`GET /api/v1/status` 返回 API 状态、模块列表、输出 artifact 数量和当前时间。

## 7. warehouse routes

`GET /api/v1/warehouse/summary` 调用 `WarehouseRepository` 加载样例仓库状态，返回摘要和 validation messages。

## 8. tools routes

`GET /api/v1/tools` 调用 `create_default_registry()` 返回 MCP 工具列表。

`GET /api/v1/tools/{tool_name}` 返回单个工具 schema。

## 9. scheduling routes

`POST /api/v1/scheduling/run` 创建 run record，并调用 `HMARSLangGraphRunner`。同步模式会直接返回 best_plan_id、best_score、Judge decision、report path 和 graph trace path。异步模式当前使用 FastAPI BackgroundTasks。

## 10. simulation routes

`POST /api/v1/simulation/run` 可以使用请求中的 plan，也可以先运行 LangGraph 获取 best_plan。随后加载 `WarehouseState`，调用 `SimulationService`，保存 simulation result 和 report，并返回指标摘要。

## 11. full-run routes

`POST /api/v1/full-run` 串联调度和可选仿真，是后续前端的一键运行入口。它返回 scheduling、simulation、artifacts 和 metadata 的结构化摘要。

## 12. runs routes

`GET /api/v1/runs` 返回最近任务。

`GET /api/v1/runs/{run_id}` 返回单个任务状态。

## 13. artifacts routes

`GET /api/v1/artifacts/{artifact_type}` 列出输出文件。

`GET /api/v1/artifacts/{artifact_type}/{filename}` 读取一个输出文件。非法 artifact_type 返回 400，文件不存在返回 404。

## 14. 错误处理

`error_handlers.py` 注册 HTTPException 和通用 Exception handler，统一返回 `APIErrorResponse`。错误响应不会暴露 API Key 或内部 traceback。

## 15. CORS

API 默认允许本地 Streamlit 和常见前端开发端口：

- `http://localhost:8501`
- `http://127.0.0.1:8501`
- `http://localhost:3000`
- `http://127.0.0.1:3000`

## 16. 后续如何接入 Streamlit

Streamlit 看板可以通过 `/api/v1/full-run` 触发完整流程，通过 `/api/v1/runs/{run_id}` 轮询状态，通过 artifacts 接口读取调度报告、LangGraph trace、LLM trace 和仿真 timeline。

## 17. 后续如何扩展数据库和 WebSocket

数据库扩展可替换 `InMemoryRunStore`，保持路由依赖接口不变。WebSocket 可以新增实时 run event 推送，但当前模块只实现 HTTP 查询式接口，避免提前引入复杂状态同步。
