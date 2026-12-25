@echo off
chcp 65001 >nul
setlocal
title TFT-LiveCoach - Windows 11 实时视觉 AI 军师

echo ==================================================
echo   TFT-LiveCoach (国服云顶之弈 PC 端游实时军师)
echo   纯像素只读 · 绝不读内存 · 绝不注入 · 绝不模拟键鼠
echo ==================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python 3.11+，请先从 https://www.python.org/downloads/ 安装并勾选 Add Python to PATH。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 首次运行：正在创建本地虚拟环境并安装 Windows 11 依赖...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    .venv\Scripts\pip.exe install -e ".[win11]"
)

echo [2/3] 校验并自动同步 P1/P2 ONNX 视觉模型与官方图标...
.venv\Scripts\python.exe scripts\sync_models.py

echo [3/3] 启动独立置顶伴随窗（请将国服云顶之弈设为 1920x1080 窗口或无边框模式）...
echo       快捷键：按 G 触发关键回合文字战略复盘（配置 DASHSCOPE_API_KEY 或 DEEPSEEK_API_KEY 启用大模型，不配默认走免费本地引擎）
echo.
.venv\Scripts\tft-livecoach.exe live --fps 2.5 --port 8788

pause
