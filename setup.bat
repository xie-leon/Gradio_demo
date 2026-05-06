@echo off
echo ========================================
echo  PDF 摘要工具 - 环境初始化
echo ========================================
echo.

:: 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

echo [1/3] 创建虚拟环境 .venv ...
python -m venv .venv
if errorlevel 1 (
    echo [错误] 创建虚拟环境失败
    pause
    exit /b 1
)
echo       完成。

echo [2/3] 安装依赖包 ...
.venv\Scripts\pip install -r requirements.txt
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接
    pause
    exit /b 1
)
echo       完成。

echo [3/3] 下载 NLTK 数据 ...
.venv\Scripts\python.exe -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
echo       完成。

echo.
echo ========================================
echo  初始化完成！运行 run.bat 启动程序
echo ========================================
pause
