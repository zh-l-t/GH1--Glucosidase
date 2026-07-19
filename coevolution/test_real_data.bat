@echo off
chcp 65001 >nul
echo ============================================================
echo 蛋白质二级结构映射与共进化分析工具 - 真实数据功能测试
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

echo 正在运行真实数据功能测试...
echo.

python test_real_data.py

if errorlevel 1 (
    echo.
    echo 测试执行失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo 测试执行完成
pause






