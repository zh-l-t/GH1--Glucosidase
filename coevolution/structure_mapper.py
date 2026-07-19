#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结构映射器
Structure Mapper

功能: 将残基水平的共进化得分映射到二级结构元件水平
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    logging.warning("matplotlib/seaborn未安装，可视化功能不可用")

class StructureMapper:
    """结构映射器类"""
    
    def __init__(self):
        """初始化映射器"""
        self.logger = logging.getLogger(__name__)
        
    def map_to_elements(self, coevolution_matrix: List[List[float]], 
                       secondary_structures: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
        """
        将残基共进化得分映射到二级结构元件
        
        Args:
            coevolution_matrix: 残基水平的共进化矩阵
            secondary_structures: 二级结构信息字典
            
        Returns:
            二级结构元件水平的共进化矩阵
        """
        self.logger.info("开始映射残基共进化得分到二级结构元件")
        
        try:
            # 创建元件映射表
            residue_to_element = self._create_residue_mapping(secondary_structures)
            
            # 获取所有元件ID
            element_ids = list(secondary_structures.keys())
            
            # 初始化元件共进化矩阵
            element_matrix = {}
            for element_id in element_ids:
                element_matrix[element_id] = {}
                for other_element_id in element_ids:
                    element_matrix[element_id][other_element_id] = 0.0
            
            # 计算元件间的共进化强度
            for i, element_id in enumerate(element_ids):
                for j, other_element_id in enumerate(element_ids):
                    if i <= j:  # 只计算上三角矩阵
                        coevolution_strength = self._calculate_element_coevolution(
                            coevolution_matrix, 
                            secondary_structures, 
                            element_id, 
                            other_element_id
                        )
                        element_matrix[element_id][other_element_id] = coevolution_strength
                        element_matrix[other_element_id][element_id] = coevolution_strength
            
            self.logger.info(f"映射完成，生成 {len(element_ids)} x {len(element_ids)} 元件矩阵")
            return element_matrix
            
        except Exception as e:
            self.logger.error(f"映射失败: {str(e)}")
            raise
    
    def _create_residue_mapping(self, secondary_structures: Dict[str, Dict]) -> Dict[int, str]:
        """创建残基到二级结构元件的映射表"""
        residue_mapping = {}
        
        for element_id, element_info in secondary_structures.items():
            start_res = element_info['start']
            end_res = element_info['end']
            
            for res_id in range(start_res, end_res + 1):
                residue_mapping[res_id] = element_id
        
        return residue_mapping
    
    def _calculate_element_coevolution(self, coevolution_matrix: List[List[float]], 
                                     secondary_structures: Dict[str, Dict],
                                     element_a: str, element_b: str) -> float:
        """
        计算两个二级结构元件间的共进化强度
        
        Args:
            coevolution_matrix: 残基共进化矩阵
            secondary_structures: 二级结构信息
            element_a: 第一个元件ID
            element_b: 第二个元件ID
            
        Returns:
            共进化强度得分
        """
        # 获取元件的残基范围
        element_a_info = secondary_structures[element_a]
        element_b_info = secondary_structures[element_b]
        
        # 调整残基索引（从0开始）
        a_start = element_a_info['start'] - 1
        a_end = element_a_info['end'] - 1
        b_start = element_b_info['start'] - 1
        b_end = element_b_info['end'] - 1
        
        # 提取相关残基对的共进化得分
        coevolution_scores = []
        
        for i in range(a_start, a_end + 1):
            for j in range(b_start, b_end + 1):
                if i < len(coevolution_matrix) and j < len(coevolution_matrix[i]):
                    score = coevolution_matrix[i][j]
                    if score > 0:  # 只考虑正得分
                        coevolution_scores.append(score)
        
        # 计算统计值
        if coevolution_scores:
            # 使用多种统计方法
            scores_array = np.array(coevolution_scores)
            
            # 主要方法：加权平均（考虑距离）
            weighted_score = self._calculate_weighted_score(
                scores_array, element_a_info, element_b_info
            )
            
            # 备用方法：最大值
            max_score = float(np.max(scores_array))
            
            # 备用方法：平均值
            mean_score = float(np.mean(scores_array))
            
            # 返回加权得分，如果没有权重信息则返回平均值
            return weighted_score if weighted_score > 0 else mean_score
        else:
            return 0.0
    
    def _calculate_weighted_score(self, scores: np.ndarray, 
                                element_a_info: Dict, element_b_info: Dict) -> float:
        """计算加权共进化得分"""
        try:
            # 基于元件类型和距离的权重
            weights = np.ones_like(scores)
            
            # 根据元件类型调整权重
            type_weights = {
                'α螺旋': 1.2,    # α螺旋通常更稳定
                'β折叠': 1.1,    # β折叠次之
                '无规卷曲': 0.8   # 无规卷曲权重较低
            }
            
            a_weight = type_weights.get(element_a_info['type'], 1.0)
            b_weight = type_weights.get(element_b_info['type'], 1.0)
            
            # 应用权重
            weights *= (a_weight + b_weight) / 2
            
            # 计算加权平均
            weighted_score = np.average(scores, weights=weights)
            
            return float(weighted_score)
            
        except Exception as e:
            self.logger.warning(f"加权计算失败: {str(e)}")
            return float(np.mean(scores))
    
    def save_element_matrix(self, element_matrix: Dict[str, Dict[str, float]], 
                           output_file: Path, format_type: str):
        """保存元件共进化矩阵到文件"""
        try:
            if format_type == 'csv':
                # 转换为DataFrame格式
                df = pd.DataFrame(element_matrix)
                df.to_csv(output_file, index=True)
                
            elif format_type == 'json':
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(element_matrix, f, ensure_ascii=False, indent=2)
                    
            elif format_type == 'excel':
                df = pd.DataFrame(element_matrix)
                df.to_excel(output_file, index=True)
                
            else:
                raise ValueError(f"不支持的输出格式: {format_type}")
            
            self.logger.info(f"元件共进化矩阵已保存到: {output_file}")
            
        except Exception as e:
            self.logger.error(f"保存元件矩阵失败: {str(e)}")
            raise
    
    def load_element_matrix(self, input_file: Path, format_type: str) -> Dict[str, Dict[str, float]]:
        """从文件加载元件共进化矩阵"""
        try:
            if format_type == 'csv':
                df = pd.read_csv(input_file, index_col=0)
                return df.to_dict()
                
            elif format_type == 'json':
                with open(input_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
                    
            elif format_type == 'excel':
                df = pd.read_excel(input_file, index_col=0)
                return df.to_dict()
                
            else:
                raise ValueError(f"不支持的输入格式: {format_type}")
                
        except Exception as e:
            self.logger.error(f"加载元件矩阵失败: {str(e)}")
            raise
    
    def create_visualization(self, element_matrix: Dict[str, Dict[str, float]], 
                           secondary_structures: Dict[str, Dict], 
                           output_file: Path):
        """创建可视化图表"""
        if not PLOTTING_AVAILABLE:
            self.logger.warning("可视化库未安装，跳过图表生成")
            return
        
        try:
            self.logger.info("生成可视化图表")
            
            # 创建图形
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('蛋白质二级结构共进化分析结果', fontsize=16, fontweight='bold')
            
            # 1. 元件共进化热图
            self._plot_coevolution_heatmap(axes[0, 0], element_matrix, secondary_structures)
            
            # 2. 元件类型分布
            self._plot_element_distribution(axes[0, 1], secondary_structures)
            
            # 3. 共进化强度分布
            self._plot_coevolution_distribution(axes[1, 0], element_matrix)
            
            # 4. 元件长度与共进化关系
            self._plot_length_coevolution_relationship(axes[1, 1], element_matrix, secondary_structures)
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图表
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"可视化图表已保存到: {output_file}")
            
        except Exception as e:
            self.logger.error(f"生成可视化图表失败: {str(e)}")
            raise
    
    def _plot_coevolution_heatmap(self, ax, element_matrix: Dict[str, Dict[str, float]], 
                                 secondary_structures: Dict[str, Dict]):
        """绘制共进化热图"""
        # 转换为numpy数组
        element_ids = list(element_matrix.keys())
        matrix_data = []
        
        for element_id in element_ids:
            row = [element_matrix[element_id][other_id] for other_id in element_ids]
            matrix_data.append(row)
        
        matrix_array = np.array(matrix_data)
        
        # 创建热图
        im = ax.imshow(matrix_array, cmap='Reds', aspect='auto')
        
        # 设置标签
        ax.set_xticks(range(len(element_ids)))
        ax.set_yticks(range(len(element_ids)))
        ax.set_xticklabels(element_ids, rotation=45, ha='right')
        ax.set_yticklabels(element_ids)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('共进化强度')
        
        ax.set_title('二级结构元件共进化热图')
        ax.set_xlabel('二级结构元件')
        ax.set_ylabel('二级结构元件')
        
        # 添加数值标签
        for i in range(len(element_ids)):
            for j in range(len(element_ids)):
                text = ax.text(j, i, f'{matrix_array[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    def _plot_element_distribution(self, ax, secondary_structures: Dict[str, Dict]):
        """绘制元件类型分布"""
        # 统计元件类型
        type_counts = {}
        for element_info in secondary_structures.values():
            element_type = element_info['type']
            type_counts[element_type] = type_counts.get(element_type, 0) + 1
        
        # 绘制饼图
        if type_counts:
            labels = list(type_counts.keys())
            sizes = list(type_counts.values())
            colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
            
            ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('二级结构元件类型分布')
        else:
            ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('二级结构元件类型分布')
    
    def _plot_coevolution_distribution(self, ax, element_matrix: Dict[str, Dict[str, float]]):
        """绘制共进化强度分布"""
        # 收集所有共进化得分
        all_scores = []
        for element_id in element_matrix:
            for other_id in element_matrix[element_id]:
                if element_id != other_id:  # 排除自相关
                    score = element_matrix[element_id][other_id]
                    all_scores.append(score)
        
        if all_scores:
            # 绘制直方图
            ax.hist(all_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax.set_xlabel('共进化强度')
            ax.set_ylabel('频次')
            ax.set_title('共进化强度分布')
            
            # 添加统计信息
            mean_score = np.mean(all_scores)
            ax.axvline(mean_score, color='red', linestyle='--', 
                      label=f'平均值: {mean_score:.3f}')
            ax.legend()
        else:
            ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('共进化强度分布')
    
    def _plot_length_coevolution_relationship(self, ax, element_matrix: Dict[str, Dict[str, float]], 
                                           secondary_structures: Dict[str, Dict]):
        """绘制元件长度与共进化关系"""
        # 收集数据
        lengths = []
        avg_coevolution = []
        
        for element_id in element_matrix:
            element_info = secondary_structures[element_id]
            length = element_info['length']
            
            # 计算平均共进化强度
            scores = [element_matrix[element_id][other_id] 
                     for other_id in element_matrix[element_id] 
                     if other_id != element_id]
            
            if scores:
                avg_score = np.mean(scores)
                lengths.append(length)
                avg_coevolution.append(avg_score)
        
        if lengths and avg_coevolution:
            # 绘制散点图
            ax.scatter(lengths, avg_coevolution, alpha=0.6, color='green')
            ax.set_xlabel('元件长度（残基数）')
            ax.set_ylabel('平均共进化强度')
            ax.set_title('元件长度与共进化强度关系')
            
            # 添加趋势线
            if len(lengths) > 1:
                z = np.polyfit(lengths, avg_coevolution, 1)
                p = np.poly1d(z)
                ax.plot(lengths, p(lengths), "r--", alpha=0.8)
        else:
            ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('元件长度与共进化强度关系')
    
    def get_element_matrix_statistics(self, element_matrix: Dict[str, Dict[str, float]]) -> Dict:
        """获取元件矩阵统计信息"""
        all_scores = []
        element_scores = {}
        
        for element_id in element_matrix:
            scores = []
            for other_id in element_matrix[element_id]:
                if element_id != other_id:  # 排除自相关
                    score = element_matrix[element_id][other_id]
                    scores.append(score)
                    all_scores.append(score)
            
            if scores:
                element_scores[element_id] = {
                    'mean': float(np.mean(scores)),
                    'max': float(np.max(scores)),
                    'min': float(np.min(scores)),
                    'std': float(np.std(scores))
                }
        
        stats = {
            'total_elements': len(element_matrix),
            'total_interactions': len(all_scores),
            'overall_mean': float(np.mean(all_scores)) if all_scores else 0.0,
            'overall_max': float(np.max(all_scores)) if all_scores else 0.0,
            'overall_min': float(np.min(all_scores)) if all_scores else 0.0,
            'element_statistics': element_scores
        }
        
        return stats
    
    def find_strongest_interactions(self, element_matrix: Dict[str, Dict[str, float]], 
                                  top_n: int = 10) -> List[Tuple]:
        """找出最强的元件间相互作用"""
        interactions = []
        
        for element_id in element_matrix:
            for other_id in element_matrix[element_id]:
                if element_id != other_id:  # 排除自相关
                    score = element_matrix[element_id][other_id]
                    interactions.append((element_id, other_id, score))
        
        # 按得分排序
        interactions.sort(key=lambda x: x[2], reverse=True)
        
        return interactions[:top_n]






