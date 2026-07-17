@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "PROJECT_DIR=E:\Users\xzy\文档\H-MARS：基于混合智能体的智能仓储多机器人协作调度与资源博弈平台 2"

cd /d "%PROJECT_DIR%"

:menu
cls
echo ================================================
echo                H-MARS 项目启动器
echo ================================================
echo 项目目录:
echo %PROJECT_DIR%
echo.
echo 说明:
echo 1 = 真实 API 模式启动
echo 2 = 非 API / Mock 模式启动
echo 3 = 停止后端和前端
echo 4 = 查看当前 .env 配置
echo 0 = 退出
echo.
echo 注意:
echo API/非API切换不会覆盖 .env 文件。
echo .env 永远保存你的真实 API 配置。
echo ================================================
echo.
set /p choice=请输入选项编号：

if "%choice%"=="1" goto start_api
if "%choice%"=="2" goto start_mock
if "%choice%"=="3" goto stop_services
if "%choice%"=="4" goto show_env
if "%choice%"=="0" goto end

echo 输入无效，请重新选择。
pause
goto menu


:check_project
if not exist ".env" (
    echo [错误] 没有找到 .env 文件。
    echo 请确认 .env 位于项目根目录。
    pause
    goto menu
)

if not exist "src\hmars" (
    echo [错误] 没有找到 src\hmars。
    echo 当前目录可能不是 H-MARS 项目根目录。
    pause
    goto menu
)
exit /b 0


:load_env
for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    set "%%A=%%B"
)
exit /b 0


:start_api
call :check_project
call :load_env

echo.
echo ================================================
echo 正在启动 H-MARS 真实 API 模式
echo ================================================
echo 当前读取到:
echo HMARS_LLM_BASE_URL=%HMARS_LLM_BASE_URL%
echo HMARS_LLM_MODEL=%HMARS_LLM_MODEL%

if "%HMARS_LLM_API_KEY%"=="" (
    echo.
    echo [错误] .env 中 HMARS_LLM_API_KEY 是空的。
    echo 无法启动真实 API 模式。
    pause
    goto menu
)

echo HMARS_LLM_API_KEY=已读取
echo.

echo 正在设置 configs/agent_config.yaml 为真实 API 模式...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
"(Get-Content 'configs/agent_config.yaml') ^
-replace '^use_llm:.*','use_llm: true' ^
-replace '^llm_provider:.*','llm_provider: openai_compatible' ^
-replace '^\s*fallback_to_mock:.*','  fallback_to_mock: false' ^
-replace '^\s*use_mock_llm_when_no_api:.*','  use_mock_llm_when_no_api: false' ^
| Set-Content 'configs/agent_config.yaml' -Encoding UTF8"

call :stop_ports_silent

echo 正在启动 FastAPI 后端...
start "H-MARS Backend API" cmd /k "cd /d ""%PROJECT_DIR%"" && set PYTHONPATH=src && set HMARS_ENV=%HMARS_ENV% && set HMARS_CONFIG_DIR=%HMARS_CONFIG_DIR% && set HMARS_DATA_DIR=%HMARS_DATA_DIR% && set HMARS_OUTPUT_DIR=%HMARS_OUTPUT_DIR% && set HMARS_LOG_LEVEL=%HMARS_LOG_LEVEL% && set HMARS_LLM_API_KEY=%HMARS_LLM_API_KEY% && set HMARS_LLM_BASE_URL=%HMARS_LLM_BASE_URL% && set HMARS_LLM_MODEL=%HMARS_LLM_MODEL% && python -m uvicorn hmars.api.app:app --reload --host 127.0.0.1 --port 8000"

echo 等待后端启动 5 秒...
timeout /t 5 /nobreak >nul

echo 正在启动 Streamlit 前端...
start "H-MARS Dashboard API" cmd /k "cd /d ""%PROJECT_DIR%"" && set PYTHONPATH=src && set HMARS_ENV=%HMARS_ENV% && set HMARS_CONFIG_DIR=%HMARS_CONFIG_DIR% && set HMARS_DATA_DIR=%HMARS_DATA_DIR% && set HMARS_OUTPUT_DIR=%HMARS_OUTPUT_DIR% && set HMARS_LOG_LEVEL=%HMARS_LOG_LEVEL% && set HMARS_LLM_API_KEY=%HMARS_LLM_API_KEY% && set HMARS_LLM_BASE_URL=%HMARS_LLM_BASE_URL% && set HMARS_LLM_MODEL=%HMARS_LLM_MODEL% && python -m streamlit run src/hmars/dashboard/app.py"

echo.
echo ================================================
echo 已启动真实 API 模式
echo 后端: http://127.0.0.1:8000/health
echo API文档: http://127.0.0.1:8000/docs
echo 前端: http://localhost:8501
echo.
echo 如果 http://127.0.0.1:8000/ 显示 Not Found 是正常的。
echo 请访问 /health 或 /docs。
echo ================================================
pause
goto menu


:start_mock
call :check_project
call :load_env

echo.
echo ================================================
echo 正在启动 H-MARS 非 API / Mock 模式
echo ================================================

echo 正在设置 configs/agent_config.yaml 为 Mock 模式...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
"(Get-Content 'configs/agent_config.yaml') ^
-replace '^use_llm:.*','use_llm: false' ^
-replace '^llm_provider:.*','llm_provider: mock' ^
-replace '^\s*fallback_to_mock:.*','  fallback_to_mock: true' ^
-replace '^\s*use_mock_llm_when_no_api:.*','  use_mock_llm_when_no_api: true' ^
| Set-Content 'configs/agent_config.yaml' -Encoding UTF8"

call :stop_ports_silent

echo 正在启动 FastAPI 后端...
start "H-MARS Backend Mock" cmd /k "cd /d ""%PROJECT_DIR%"" && set PYTHONPATH=src && set HMARS_ENV=development && set HMARS_CONFIG_DIR=configs && set HMARS_DATA_DIR=data/sample && set HMARS_OUTPUT_DIR=outputs && set HMARS_LOG_LEVEL=INFO && set HMARS_LLM_API_KEY= && set HMARS_LLM_BASE_URL= && set HMARS_LLM_MODEL= && python -m uvicorn hmars.api.app:app --reload --host 127.0.0.1 --port 8000"

echo 等待后端启动 5 秒...
timeout /t 5 /nobreak >nul

echo 正在启动 Streamlit 前端...
start "H-MARS Dashboard Mock" cmd /k "cd /d ""%PROJECT_DIR%"" && set PYTHONPATH=src && set HMARS_ENV=development && set HMARS_CONFIG_DIR=configs && set HMARS_DATA_DIR=data/sample && set HMARS_OUTPUT_DIR=outputs && set HMARS_LOG_LEVEL=INFO && set HMARS_LLM_API_KEY= && set HMARS_LLM_BASE_URL= && set HMARS_LLM_MODEL= && python -m streamlit run src/hmars/dashboard/app.py"

echo.
echo ================================================
echo 已启动非 API / Mock 模式
echo 后端: http://127.0.0.1:8000/health
echo 前端: http://localhost:8501
echo ================================================
pause
goto menu


:stop_services
echo.
echo 正在停止 H-MARS 后端和前端...
call :stop_ports_silent
echo 已停止占用 8000 和 8501 端口的服务。
pause
goto menu


:stop_ports_silent
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-NetTCPConnection -LocalPort 8000,8501 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"
exit /b 0


:show_env
call :check_project
call :load_env
cls
echo ================================================
echo 当前 .env 配置
echo ================================================
echo HMARS_ENV=%HMARS_ENV%
echo HMARS_CONFIG_DIR=%HMARS_CONFIG_DIR%
echo HMARS_DATA_DIR=%HMARS_DATA_DIR%
echo HMARS_OUTPUT_DIR=%HMARS_OUTPUT_DIR%
echo HMARS_LOG_LEVEL=%HMARS_LOG_LEVEL%
echo HMARS_LLM_BASE_URL=%HMARS_LLM_BASE_URL%
echo HMARS_LLM_MODEL=%HMARS_LLM_MODEL%

if "%HMARS_LLM_API_KEY%"=="" (
    echo HMARS_LLM_API_KEY=空
) else (
    echo HMARS_LLM_API_KEY=已配置
)
echo.
echo 如果要真实 API 生效:
echo 1. .env 里 API_KEY 不能空
echo 2. 选择启动器菜单 1
echo 3. 重新运行 H-MARS
echo 4. 前端 Agents 表格应显示 real_api
echo ================================================
pause
goto menu


:end
echo 已退出 H-MARS 启动器。
pause
exit /b 0