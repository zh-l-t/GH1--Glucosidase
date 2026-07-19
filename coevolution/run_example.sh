#!/bin/bash

echo "============================================================"
echo "蛋白质二级结构映射与共进化分析工具 - 示例运行脚本"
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

echo "正在安装依赖包..."
$PIP_CMD install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "警告: 部分依赖包安装失败，程序可能无法正常运行"
    echo
fi

echo
echo "正在运行示例分析..."
$PYTHON_CMD example.py
if [ $? -ne 0 ]; then
    echo
    echo "示例运行失败，请检查错误信息"
    exit 1
fi

echo
echo "示例运行完成！"
echo "结果文件保存在 example_results 目录中"
echo

# 显示结果文件
if [ -d "example_results" ]; then
    echo "生成的结果文件:"
    ls -la example_results/
fi

echo
echo "按任意键退出..."
read -n 1






