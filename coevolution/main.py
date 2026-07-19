#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
蛋白质二级结构映射与共进化分析主程序
Protein Secondary Structure Mapping and Co-evolution Analysis Main Program

作者: AI Assistant
功能: 实现蛋白质二级结构元件识别、共进化分析和结构映射
"""

import os
import sys
import argparse
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

from secondary_structure_analyzer import SecondaryStructureAnalyzer
from coevolution_analyzer import CoevolutionAnalyzer
from structure_mapper import StructureMapper
from utils import setup_logging, validate_input_files

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="蛋白质二级结构映射与共进化分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基于PDB结构文件分析
  python main.py --pdb protein.pdb --output results/
  
  # 基于FASTA序列文件分析
  python main.py --fasta protein.fasta --output results/
  
  # 指定共进化分析工具
  python main.py --pdb protein.pdb --tool psicov --output results/
        """
    )
    
    # 输入文件参数
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--pdb', type=str, help='PDB结构文件路径')
    input_group.add_argument('--fasta', type=str, help='FASTA序列文件路径')
    
    # 分析参数
    parser.add_argument('--output', type=str, default='results', 
                       help='输出目录路径 (默认: results)')
    parser.add_argument('--tool', type=str, choices=['psicov', 'ccmpred', 'deepmetapsicov'], 
                       default='psicov', help='共进化分析工具 (默认: psicov)')
    parser.add_argument('--database', type=str, default='uniprot',
                       help='同源序列搜索数据库 (默认: uniprot)')
    parser.add_argument('--evalue', type=float, default=1e-5,
                       help='序列搜索E-value阈值 (默认: 1e-5)')
    parser.add_argument('--iterations', type=int, default=3,
                       help='序列搜索迭代次数 (默认: 3)')
    
    # 输出选项
    parser.add_argument('--format', type=str, choices=['csv', 'json', 'excel'], 
                       default='csv', help='输出格式 (默认: csv)')
    parser.add_argument('--plot', action='store_true', 
                       help='生成可视化图表')
    parser.add_argument('--verbose', action='store_true', 
                       help='详细输出模式')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging(args.verbose)
    logger.info("开始蛋白质二级结构映射与共进化分析")
    
    try:
        # 创建输出目录
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 验证输入文件
        input_file = args.pdb or args.fasta
        if not validate_input_files(input_file):
            logger.error(f"输入文件无效: {input_file}")
            return 1
        
        # 步骤1: 确定蛋白质的二级结构元件及区间
        logger.info("步骤1: 分析蛋白质二级结构")
        structure_analyzer = SecondaryStructureAnalyzer()
        
        if args.pdb:
            logger.info(f"基于PDB结构文件分析: {args.pdb}")
            secondary_structures = structure_analyzer.analyze_from_pdb(args.pdb)
        else:
            logger.info(f"基于FASTA序列文件分析: {args.fasta}")
            secondary_structures = structure_analyzer.analyze_from_sequence(args.fasta)
        
        # 保存二级结构信息
        structure_file = output_dir / "secondary_structures.json"
        structure_analyzer.save_structures(secondary_structures, structure_file)
        logger.info(f"二级结构信息已保存到: {structure_file}")
        
        # 步骤2: 进行残基水平的共进化分析
        logger.info("步骤2: 进行共进化分析")
        coevolution_analyzer = CoevolutionAnalyzer(
            tool=args.tool,
            database=args.database,
            evalue=args.evalue,
            iterations=args.iterations
        )
        
        # 获取序列
        if args.fasta:
            sequence = structure_analyzer.get_sequence_from_fasta(args.fasta)
        else:
            sequence = structure_analyzer.get_sequence_from_pdb(args.pdb)
        
        # 执行共进化分析
        coevolution_matrix = coevolution_analyzer.analyze(sequence, output_dir)
        
        # 保存共进化矩阵
        matrix_file = output_dir / f"coevolution_matrix.{args.format}"
        coevolution_analyzer.save_matrix(coevolution_matrix, matrix_file, args.format)
        logger.info(f"共进化矩阵已保存到: {matrix_file}")
        
        # 步骤3: 将残基共进化得分映射到二级结构元件
        logger.info("步骤3: 映射到二级结构元件")
        structure_mapper = StructureMapper()
        
        # 生成二级结构元件水平的共进化矩阵
        element_matrix = structure_mapper.map_to_elements(
            coevolution_matrix, 
            secondary_structures
        )
        
        # 保存元件矩阵
        element_file = output_dir / f"element_coevolution_matrix.{args.format}"
        structure_mapper.save_element_matrix(element_matrix, element_file, args.format)
        logger.info(f"元件共进化矩阵已保存到: {element_file}")
        
        # 生成可视化图表
        if args.plot:
            logger.info("生成可视化图表")
            plot_file = output_dir / "coevolution_visualization.png"
            structure_mapper.create_visualization(
                element_matrix, 
                secondary_structures, 
                plot_file
            )
            logger.info(f"可视化图表已保存到: {plot_file}")
        
        # 生成分析报告
        report_file = output_dir / "analysis_report.txt"
        generate_analysis_report(
            secondary_structures, 
            coevolution_matrix, 
            element_matrix, 
            report_file
        )
        logger.info(f"分析报告已保存到: {report_file}")
        
        logger.info("分析完成！")
        return 0
        
    except Exception as e:
        logger.error(f"分析过程中发生错误: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

def generate_analysis_report(secondary_structures, coevolution_matrix, element_matrix, report_file):
    """生成分析报告"""
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("蛋白质二级结构映射与共进化分析报告\n")
        f.write("=" * 50 + "\n\n")
        
        # 二级结构信息
        f.write("1. 二级结构元件信息\n")
        f.write("-" * 30 + "\n")
        for element_id, element_info in secondary_structures.items():
            f.write(f"{element_id}: {element_info['type']} "
                   f"(残基 {element_info['start']}-{element_info['end']})\n")
        f.write(f"\n总计: {len(secondary_structures)} 个二级结构元件\n\n")
        
        # 共进化矩阵信息
        f.write("2. 共进化分析信息\n")
        f.write("-" * 30 + "\n")
        f.write(f"残基数量: {len(coevolution_matrix)}\n")
        f.write(f"矩阵维度: {len(coevolution_matrix)} x {len(coevolution_matrix)}\n")
        
        # 统计信息
        import numpy as np
        matrix_array = np.array(coevolution_matrix)
        f.write(f"平均共进化得分: {np.mean(matrix_array):.4f}\n")
        f.write(f"最大共进化得分: {np.max(matrix_array):.4f}\n")
        f.write(f"最小共进化得分: {np.min(matrix_array):.4f}\n\n")
        
        # 元件共进化信息
        f.write("3. 二级结构元件共进化信息\n")
        f.write("-" * 30 + "\n")
        f.write(f"元件矩阵维度: {len(element_matrix)} x {len(element_matrix)}\n")
        
        # 找出最强的元件间共进化关系
        element_array = np.array(element_matrix)
        max_idx = np.unravel_index(np.argmax(element_array), element_array.shape)
        max_value = element_array[max_idx]
        f.write(f"最强元件间共进化: {max_value:.4f}\n")
        
        f.write("\n分析完成时间: " + str(Path(__file__).stat().st_mtime))

if __name__ == "__main__":
    sys.exit(main())






