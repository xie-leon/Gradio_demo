@echo off
echo 正在启动 PDF 摘要提取工具...
echo.

:: 检查虚拟环境是否存在
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 虚拟环境不存在，请先运行 setup.bat 初始化环境。
    pause
    exit /b 1
)

:: 使用虚拟环境运行
.venv\Scripts\python.exe app.py

pause
