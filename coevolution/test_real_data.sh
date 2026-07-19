#!/bin/bash

echo "============================================================"
echo "蛋白质二级结构映射与共进化分析工具 - 真实数据功能测试"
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

echo "正在运行真实数据功能测试..."
echo

$PYTHON_CMD test_real_data.py

if [ $? -ne 0 ]; then
    echo
    echo "测试执行失败，请检查错误信息"
    exit 1
fi

echo
echo "测试执行完成"






