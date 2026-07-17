# H-MARS Troubleshooting

## 1. PYTHONPATH 找不到 hmars

在 PowerShell 中执行 `$env:PYTHONPATH="src"` 后再运行命令。

## 2. FastAPI 启动失败

确认已安装依赖并运行 `uvicorn hmars.api.app:app --reload`。

## 3. Streamlit 连接不上后端

先启动 FastAPI，再刷新 Dashboard；也可以在侧边栏检查 API Base URL。

## 4. port 8000 被占用

换端口运行：`uvicorn hmars.api.app:app --reload --port 8001`。

## 5. port 8501 被占用

换端口运行：`streamlit run src/hmars/dashboard/app.py --server.port 8502`。

## 6. 没有真实 LLM API

系统会 fallback 到 MockLLM，仍可完整运行。

## 7. langgraph 导入失败

执行 `pip install -r requirements.txt`。

## 8. pydantic 版本问题

项目基于 Pydantic v2，建议使用 requirements.txt 中的环境。

## 9. Windows 路径问题

尽量从项目根目录运行命令，不要手动拼接中文路径。

## 10. artifacts 为空

先运行 CLI workflow 或 Dashboard 中的一键 full-run。

## 11. full-run 时间较长

首次运行会执行 LangGraph、工具链、仿真和报告保存，属于正常现象。

## 12. pytest 某些测试失败

先确认依赖完整，再运行 `pytest -q` 查看具体失败项。

## 13. 如何清理 outputs

演示前可以备份后手动清理 outputs 下旧文件。不要删除 data、src、configs 或 tests。
