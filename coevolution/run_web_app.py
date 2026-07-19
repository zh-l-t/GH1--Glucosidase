#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
蛋白质二级结构映射与共进化分析工具 - Web应用启动脚本
Protein Secondary Structure Mapping and Co-evolution Analysis Tool - Web App Launcher

功能: 启动Web应用并提供用户友好的界面
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """检查必要的依赖包"""
    required_packages = ['flask', 'numpy', 'pandas', 'biopython']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    return missing_packages

def install_dependencies():
    """安装缺失的依赖包"""
    print("正在安装缺失的依赖包...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("依赖包安装完成！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"依赖包安装失败: {e}")
        return False

def create_directories():
    """创建必要的目录"""
    directories = ['uploads', 'results', 'templates']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("目录结构检查完成！")

def main():
    """主函数"""
    print("=" * 60)
    print("蛋白质二级结构映射与共进化分析工具 - Web应用")
    print("Protein Secondary Structure Mapping and Co-evolution Analysis Tool")
    print("=" * 60)
    print()
    
    # 检查Python版本
    if sys.version_info < (3, 7):
        print("错误: 需要Python 3.7或更高版本")
        print(f"当前版本: {sys.version}")
        return 1
    
    print(f"Python版本: {sys.version.split()[0]}")
    print()
    
    # 检查依赖包
    print("检查依赖包...")
    missing_packages = check_dependencies()
    
    if missing_packages:
        print(f"缺失的依赖包: {', '.join(missing_packages)}")
        print()
        
        response = input("是否自动安装缺失的依赖包？(y/n): ").lower().strip()
        if response in ['y', 'yes', '是']:
            if not install_dependencies():
                print("依赖包安装失败，请手动安装后重试")
                return 1
        else:
            print("请手动安装缺失的依赖包后重试")
            print("运行命令: pip install -r requirements.txt")
            return 1
    
    print("所有依赖包检查通过！")
    print()
    
    # 创建目录
    print("检查目录结构...")
    create_directories()
    print()
    
    # 启动Web应用
    print("正在启动Web应用...")
    print("应用将在 http://localhost:5000 上运行")
    print("按 Ctrl+C 停止应用")
    print()
    
    try:
        # 导入并启动Flask应用
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n应用已停止")
        return 0
    except Exception as e:
        print(f"启动失败: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main())






