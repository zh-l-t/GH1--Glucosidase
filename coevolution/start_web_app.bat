@echo off
chcp 65001 >nul
echo ============================================================
echo 蛋白质二级结构映射与共进化分析工具 - Web应用启动脚本
echo ============================================================
echo.

echo 正在检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请先安装Python 3.7或更高版本
    pause
    exit /b 1
)

echo Python环境检查通过
echo.

echo 正在启动Web应用...
echo 应用将在 http://localhost:5000 上运行
echo 按 Ctrl+C 停止应用
echo.

python run_web_app.py

if errorlevel 1 (
    echo.
    echo Web应用启动失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo Web应用已停止
pause






