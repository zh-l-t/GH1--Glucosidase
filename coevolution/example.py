#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
蛋白质二级结构映射与共进化分析示例脚本
Example Script for Protein Secondary Structure Mapping and Co-evolution Analysis

功能: 演示如何使用各个模块进行蛋白质分析
"""

import os
import sys
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

from secondary_structure_analyzer import SecondaryStructureAnalyzer
from coevolution_analyzer import CoevolutionAnalyzer
from structure_mapper import StructureMapper
from utils import setup_logging, create_sample_data, print_dependency_report

def main():
    """主函数"""
    print("=" * 60)
    print("蛋白质二级结构映射与共进化分析工具 - 示例脚本")
    print("=" * 60)
    
    # 设置日志
    logger = setup_logging(verbose=True)
    logger.info("开始示例分析")
    
    # 检查依赖
    print("\n1. 检查系统依赖...")
    print_dependency_report()
    
    # 创建示例数据
    print("\n2. 创建示例数据...")
    sample_dir = Path("sample_data")
    sample_files = create_sample_data(sample_dir)
    
    print("创建的示例文件:")
    for file_type, file_path in sample_files.items():
        print(f"  {file_type}: {file_path}")
    
    try:
        # 步骤1: 分析二级结构
        print("\n3. 分析蛋白质二级结构...")
        structure_analyzer = SecondaryStructureAnalyzer()
        
        # 从PDB文件分析
        pdb_file = sample_files['pdb']
        logger.info(f"分析PDB文件: {pdb_file}")
        
        secondary_structures = structure_analyzer.analyze_from_pdb(str(pdb_file))
        
        print("识别到的二级结构元件:")
        for element_id, element_info in secondary_structures.items():
            print(f"  {element_id}: {element_info['type']} "
                  f"(残基 {element_info['start']}-{element_info['end']}, "
                  f"长度: {element_info['length']})")
        
        # 保存二级结构信息
        output_dir = Path("example_results")
        output_dir.mkdir(exist_ok=True)
        
        structure_file = output_dir / "secondary_structures.json"
        structure_analyzer.save_structures(secondary_structures, structure_file)
        print(f"二级结构信息已保存到: {structure_file}")
        
        # 步骤2: 进行共进化分析
        print("\n4. 进行共进化分析...")
        coevolution_analyzer = CoevolutionAnalyzer(
            tool='psicov',
            database='uniprot',
            evalue=1e-5,
            iterations=2
        )
        
        # 获取序列
        sequence = structure_analyzer.get_sequence_from_pdb(str(pdb_file))
        logger.info(f"蛋白质序列长度: {len(sequence)}")
        
        # 执行共进化分析
        coevolution_matrix = coevolution_analyzer.analyze(sequence, output_dir)
        
        # 保存共进化矩阵
        matrix_file = output_dir / "coevolution_matrix.csv"
        coevolution_analyzer.save_matrix(coevolution_matrix, matrix_file, 'csv')
        print(f"共进化矩阵已保存到: {matrix_file}")
        
        # 获取矩阵统计信息
        matrix_stats = coevolution_analyzer.get_matrix_statistics(coevolution_matrix)
        print(f"共进化矩阵统计信息:")
        print(f"  维度: {matrix_stats['dimensions']}")
        print(f"  平均值: {matrix_stats['mean']:.4f}")
        print(f"  最大值: {matrix_stats['max']:.4f}")
        print(f"  最小值: {matrix_stats['min']:.4f}")
        
        # 步骤3: 映射到二级结构元件
        print("\n5. 映射到二级结构元件...")
        structure_mapper = StructureMapper()
        
        # 生成二级结构元件水平的共进化矩阵
        element_matrix = structure_mapper.map_to_elements(
            coevolution_matrix, 
            secondary_structures
        )
        
        # 保存元件矩阵
        element_file = output_dir / "element_coevolution_matrix.csv"
        structure_mapper.save_element_matrix(element_matrix, element_file, 'csv')
        print(f"元件共进化矩阵已保存到: {element_file}")
        
        # 获取元件矩阵统计信息
        element_stats = structure_mapper.get_element_matrix_statistics(element_matrix)
        print(f"元件共进化矩阵统计信息:")
        print(f"  元件数量: {element_stats['total_elements']}")
        print(f"  相互作用总数: {element_stats['total_interactions']}")
        print(f"  整体平均强度: {element_stats['overall_mean']:.4f}")
        
        # 找出最强的相互作用
        strongest_interactions = structure_mapper.find_strongest_interactions(element_matrix, top_n=5)
        print(f"\n最强的5个元件间相互作用:")
        for i, (element_a, element_b, score) in enumerate(strongest_interactions, 1):
            print(f"  {i}. {element_a} ↔ {element_b}: {score:.4f}")
        
        # 生成可视化图表
        print("\n6. 生成可视化图表...")
        plot_file = output_dir / "coevolution_visualization.png"
        structure_mapper.create_visualization(
            element_matrix, 
            secondary_structures, 
            plot_file
        )
        print(f"可视化图表已保存到: {plot_file}")
        
        # 生成分析报告
        print("\n7. 生成分析报告...")
        report_file = output_dir / "example_analysis_report.txt"
        generate_example_report(
            secondary_structures, 
            coevolution_matrix, 
            element_matrix, 
            report_file
        )
        print(f"分析报告已保存到: {report_file}")
        
        print("\n" + "=" * 60)
        print("示例分析完成！")
        print(f"所有结果文件保存在: {output_dir}")
        print("=" * 60)
        
    except Exception as e:
        logger.error(f"示例分析过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

def generate_example_report(secondary_structures, coevolution_matrix, element_matrix, report_file):
    """生成示例分析报告"""
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("蛋白质二级结构映射与共进化分析 - 示例分析报告\n")
        f.write("=" * 60 + "\n\n")
        
        # 基本信息
        f.write("分析概述\n")
        f.write("-" * 20 + "\n")
        f.write(f"分析时间: {Path(__file__).stat().st_mtime}\n")
        f.write(f"二级结构元件数量: {len(secondary_structures)}\n")
        f.write(f"残基数量: {len(coevolution_matrix)}\n")
        f.write(f"元件矩阵维度: {len(element_matrix)} x {len(element_matrix)}\n\n")
        
        # 二级结构详情
        f.write("二级结构元件详情\n")
        f.write("-" * 25 + "\n")
        for element_id, element_info in secondary_structures.items():
            f.write(f"{element_id}:\n")
            f.write(f"  类型: {element_info['type']}\n")
            f.write(f"  位置: 残基 {element_info['start']}-{element_info['end']}\n")
            f.write(f"  长度: {element_info['length']} 残基\n")
            f.write(f"  序列: {get_element_sequence(element_info)}\n\n")
        
        # 共进化分析结果
        f.write("共进化分析结果\n")
        f.write("-" * 20 + "\n")
        import numpy as np
        matrix_array = np.array(coevolution_matrix)
        f.write(f"残基共进化矩阵统计:\n")
        f.write(f"  平均得分: {np.mean(matrix_array):.4f}\n")
        f.write(f"  标准差: {np.std(matrix_array):.4f}\n")
        f.write(f"  最大值: {np.max(matrix_array):.4f}\n")
        f.write(f"  最小值: {np.min(matrix_array):.4f}\n\n")
        
        # 元件间相互作用
        f.write("元件间共进化相互作用\n")
        f.write("-" * 25 + "\n")
        strongest_interactions = sorted(
            [(a, b, score) for a in element_matrix for b in element_matrix[a] if a != b],
            key=lambda x: x[2],
            reverse=True
        )[:10]
        
        for i, (element_a, element_b, score) in enumerate(strongest_interactions, 1):
            f.write(f"{i:2d}. {element_a:8} ↔ {element_b:8}: {score:.4f}\n")
        
        f.write("\n分析完成！\n")

def get_element_sequence(element_info):
    """获取元件序列（示例）"""
    # 这里应该从实际的蛋白质序列中提取
    # 为了演示，返回示例序列
    return "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVFVDVWAIKCKLVEAG"[
        element_info['start']-1:element_info['end']
    ]

if __name__ == "__main__":
    sys.exit(main())






