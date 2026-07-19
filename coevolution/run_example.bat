@echo off
chcp 65001 >nul
echo ============================================================
echo 蛋白质二级结构映射与共进化分析工具 - 示例运行脚本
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

echo 正在安装依赖包...
pip install -r requirements.txt
if errorlevel 1 (
    echo 警告: 部分依赖包安装失败，程序可能无法正常运行
    echo.
)

echo.
echo 正在运行示例分析...
python example.py
if errorlevel 1 (
    echo.
    echo 示例运行失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo 示例运行完成！
echo 结果文件保存在 example_results 目录中
echo.
pause






