#!/bin/bash

echo "============================================================"
echo "蛋白质二级结构映射与共进化分析工具 - Web应用启动脚本"
echo "============================================================"
echo

# 检查Python环境
echo "正在检查Python环境..."
if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        echo "错误: 未找到Python，请先安装Python 3.7或更高版本"
        exit 1
    else
        PYTHON_CMD="python"
    fi
else
    PYTHON_CMD="python3"
fi

echo "Python环境检查通过: $($PYTHON_CMD --version)"
echo

# 检查pip
if ! command -v pip3 &> /dev/null; then
    if ! command -v pip &> /dev/null; then
        echo "错误: 未找到pip，请先安装pip"
        exit 1
    else
        PIP_CMD="pip"
    fi
else
    PIP_CMD="pip3"
fi

echo "正在启动Web应用..."
echo "应用将在 http://localhost:5000 上运行"
echo "按 Ctrl+C 停止应用"
echo

$PYTHON_CMD run_web_app.py

if [ $? -ne 0 ]; then
    echo
    echo "Web应用启动失败，请检查错误信息"
    exit 1
fi

echo
echo "Web应用已停止"






