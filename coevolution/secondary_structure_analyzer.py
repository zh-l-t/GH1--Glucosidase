#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二级结构分析器
Secondary Structure Analyzer

功能: 从PDB文件或FASTA序列中提取蛋白质二级结构信息
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

try:
    from Bio import PDB
    from Bio.PDB.DSSP import DSSP
    from Bio.PDB.Polypeptide import PPBuilder
    from Bio import SeqIO
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False
    logging.warning("BioPython未安装，将使用备用方法")

try:
    import psipred
    PSIPRED_AVAILABLE = True
except ImportError:
    PSIPRED_AVAILABLE = False
    logging.warning("PSIPRED未安装，将使用基于规则的预测")

class SecondaryStructureAnalyzer:
    """二级结构分析器类"""
    
    def __init__(self):
        """初始化分析器"""
        self.logger = logging.getLogger(__name__)
        self.dssp_executable = self._find_dssp()
        
    def _find_dssp(self) -> Optional[str]:
        """查找DSSP可执行文件"""
        # 常见的DSSP安装路径
        possible_paths = [
            "dssp",
            "/usr/bin/dssp",
            "/usr/local/bin/dssp",
            "C:/Program Files/dssp/dssp.exe",
            "C:/dssp/dssp.exe"
        ]
        
        for path in possible_paths:
            if Path(path).exists() or self._check_command(path):
                return path
        return None
    
    def _check_command(self, command: str) -> bool:
        """检查命令是否可用"""
        import subprocess
        try:
            subprocess.run([command, "--version"], 
                         capture_output=True, check=True, timeout=5)
            return True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
            return False
    
    def analyze_from_pdb(self, pdb_file: str) -> Dict[str, Dict]:
        """
        从PDB文件分析二级结构
        
        Args:
            pdb_file: PDB文件路径
            
        Returns:
            二级结构信息字典
        """
        if not BIOPYTHON_AVAILABLE:
            raise ImportError("需要安装BioPython库")
        
        self.logger.info(f"从PDB文件分析二级结构: {pdb_file}")
        
        try:
            # 解析PDB文件
            parser = PDB.PDBParser(QUIET=True)
            structure = parser.get_structure('protein', pdb_file)
            
            # 获取第一个模型和链
            model = structure[0]
            chain = list(model.child_list)[0]
            
            # 使用DSSP分析二级结构
            if self.dssp_executable:
                secondary_structures = self._analyze_with_dssp(chain, pdb_file)
            else:
                secondary_structures = self._analyze_with_biopython(chain)
            
            # 整理二级结构信息
            organized_structures = self._organize_structures(secondary_structures)
            
            self.logger.info(f"识别到 {len(organized_structures)} 个二级结构元件")
            return organized_structures
            
        except Exception as e:
            self.logger.error(f"PDB文件分析失败: {str(e)}")
            raise
    
    def _analyze_with_dssp(self, chain, pdb_file: str) -> List[Tuple]:
        """使用DSSP分析二级结构"""
        try:
            # 创建临时PDB文件（只包含目标链）
            temp_pdb = Path(pdb_file).parent / f"temp_{Path(pdb_file).stem}.pdb"
            
            with open(temp_pdb, 'w') as f:
                for atom in chain.get_atoms():
                    f.write(atom.get_full_id())
            
            # 运行DSSP
            import subprocess
            result = subprocess.run([self.dssp_executable, str(temp_pdb)], 
                                 capture_output=True, text=True, check=True)
            
            # 解析DSSP输出
            structures = []
            for line in result.stdout.split('\n'):
                if line.startswith('  #') or not line.strip():
                    continue
                
                parts = line.split()
                if len(parts) >= 4:
                    res_id = int(parts[0])
                    ss_type = parts[2]
                    if ss_type != '!':
                        structures.append((res_id, ss_type))
            
            # 清理临时文件
            temp_pdb.unlink()
            return structures
            
        except Exception as e:
            self.logger.warning(f"DSSP分析失败，使用备用方法: {str(e)}")
            return self._analyze_with_biopython(chain)
    
    def _analyze_with_biopython(self, chain) -> List[Tuple]:
        """使用BioPython分析二级结构（备用方法）"""
        structures = []
        
        # 基于几何特征推断二级结构
        for residue in chain:
            if residue.id[0] == ' ':  # 只处理标准残基
                res_id = residue.id[1]
                
                # 简化的二级结构推断
                ss_type = self._infer_secondary_structure(residue)
                structures.append((res_id, ss_type))
        
        return structures
    
    def _infer_secondary_structure(self, residue) -> str:
        """基于残基几何特征推断二级结构"""
        try:
            # 获取主链原子
            if 'CA' in residue and 'N' in residue and 'C' in residue:
                ca_pos = residue['CA'].get_coord()
                n_pos = residue['N'].get_coord()
                c_pos = residue['C'].get_coord()
                
                # 计算二面角（简化版本）
                # 这里应该实现更复杂的几何分析
                # 暂时返回默认值
                return 'C'  # 无规卷曲
            else:
                return 'C'
        except:
            return 'C'
    
    def _organize_structures(self, structures: List[Tuple]) -> Dict[str, Dict]:
        """整理二级结构信息"""
        organized = {}
        current_type = None
        current_start = None
        current_end = None
        element_count = {'H': 0, 'E': 0, 'C': 0}
        
        for res_id, ss_type in structures:
            if ss_type != current_type:
                # 保存前一个结构
                if current_type is not None:
                    element_id = self._get_element_id(current_type, element_count[current_type])
                    organized[element_id] = {
                        'type': self._get_type_name(current_type),
                        'start': current_start,
                        'end': current_end,
                        'length': current_end - current_start + 1
                    }
                
                # 开始新结构
                current_type = ss_type
                current_start = res_id
                current_end = res_id
                element_count[ss_type] += 1
            else:
                current_end = res_id
        
        # 保存最后一个结构
        if current_type is not None:
            element_id = self._get_element_id(current_type, element_count[current_type])
            organized[element_id] = {
                'type': self._get_type_name(current_type),
                'start': current_start,
                'end': current_end,
                'length': current_end - current_start + 1
            }
        
        return organized
    
    def _get_element_id(self, ss_type: str, count: int) -> str:
        """生成二级结构元件ID"""
        type_map = {'H': 'α', 'E': 'β', 'C': 'C'}
        return f"{type_map.get(ss_type, 'X')}{count}"
    
    def _get_type_name(self, ss_type: str) -> str:
        """获取二级结构类型名称"""
        type_names = {
            'H': 'α螺旋',
            'E': 'β折叠',
            'C': '无规卷曲',
            'B': 'β桥',
            'G': '3-10螺旋',
            'I': 'π螺旋',
            'T': '氢键转角',
            'S': '弯曲'
        }
        return type_names.get(ss_type, '未知')
    
    def analyze_from_sequence(self, fasta_file: str) -> Dict[str, Dict]:
        """
        从FASTA序列预测二级结构
        
        Args:
            fasta_file: FASTA文件路径
            
        Returns:
            预测的二级结构信息字典
        """
        self.logger.info(f"从FASTA序列预测二级结构: {fasta_file}")
        
        try:
            # 读取序列
            sequence = self.get_sequence_from_fasta(fasta_file)
            
            # 使用PSIPRED预测
            if PSIPRED_AVAILABLE:
                secondary_structures = self._predict_with_psipred(sequence)
            else:
                secondary_structures = self._predict_with_rules(sequence)
            
            # 整理预测结果
            organized_structures = self._organize_structures(secondary_structures)
            
            self.logger.info(f"预测到 {len(organized_structures)} 个二级结构元件")
            return organized_structures
            
        except Exception as e:
            self.logger.error(f"序列分析失败: {str(e)}")
            raise
    
    def _predict_with_psipred(self, sequence: str) -> List[Tuple]:
        """使用PSIPRED预测二级结构"""
        try:
            # 这里应该调用PSIPRED API或命令行工具
            # 暂时返回基于规则的预测
            return self._predict_with_rules(sequence)
        except Exception as e:
            self.logger.warning(f"PSIPRED预测失败，使用备用方法: {str(e)}")
            return self._predict_with_rules(sequence)
    
    def _predict_with_rules(self, sequence: str) -> List[Tuple]:
        """基于真实生物学原理的二级结构预测"""
        self.logger.info("使用生物学规则预测二级结构")
        
        structures = []
        
        # 基于Chou-Fasman方法的氨基酸倾向性（来自实验数据）
        helix_propensity = {
            'A': 1.42, 'R': 0.98, 'N': 0.67, 'D': 1.01, 'C': 0.70,
            'Q': 1.11, 'E': 1.51, 'G': 0.57, 'H': 1.00, 'I': 1.08,
            'L': 1.21, 'K': 1.16, 'M': 1.45, 'F': 1.13, 'P': 0.57,
            'S': 0.77, 'T': 0.83, 'W': 1.08, 'Y': 0.69, 'V': 1.06
        }
        
        sheet_propensity = {
            'A': 0.83, 'R': 0.93, 'N': 1.56, 'D': 1.60, 'C': 1.19,
            'Q': 1.27, 'E': 0.37, 'G': 0.75, 'H': 0.87, 'I': 1.60,
            'L': 1.30, 'K': 0.74, 'M': 1.05, 'F': 1.38, 'P': 0.55,
            'S': 1.67, 'T': 1.14, 'W': 1.37, 'Y': 1.47, 'V': 1.70
        }
        
        # 滑动窗口分析（窗口大小6，步长1）
        window_size = 6
        predictions = []
        
        for i in range(len(sequence) - window_size + 1):
            window = sequence[i:i+window_size]
            
            # 计算窗口内的平均倾向性
            avg_helix = sum(helix_propensity.get(aa, 1.0) for aa in window) / window_size
            avg_sheet = sum(sheet_propensity.get(aa, 1.0) for aa in window) / window_size
            
            # 预测该位置的二级结构
            if avg_helix > avg_sheet and avg_helix > 1.0:
                predictions.append(('H', i + window_size//2))
            elif avg_sheet > avg_helix and avg_sheet > 1.0:
                predictions.append(('E', i + window_size//2))
            else:
                predictions.append(('C', i + window_size//2))
        
        # 合并连续的相同预测
        current_type = None
        current_start = 1
        current_end = 1
        
        for pred_type, pos in predictions:
            if pred_type != current_type:
                # 保存前一个结构
                if current_type:
                    for i in range(current_start, current_end + 1):
                        structures.append((i, current_type))
                
                # 开始新结构
                current_type = pred_type
                current_start = pos
                current_end = pos
            else:
                current_end = pos
        
        # 保存最后一个结构
        if current_type:
            for i in range(current_start, current_end + 1):
                structures.append((i, current_type))
        
        # 填充缺失的位置
        filled_structures = []
        for i in range(1, len(sequence) + 1):
            # 查找该位置的预测
            found = False
            for pos, ss_type in structures:
                if pos == i:
                    filled_structures.append((i, ss_type))
                    found = True
                    break
            
            if not found:
                # 如果没有预测，使用默认值
                filled_structures.append((i, 'C'))
        
        return filled_structures
    
    def get_sequence_from_fasta(self, fasta_file: str) -> str:
        """从FASTA文件获取序列"""
        if not BIOPYTHON_AVAILABLE:
            raise ImportError("需要安装BioPython库")
        
        with open(fasta_file, 'r') as f:
            for record in SeqIO.parse(f, "fasta"):
                return str(record.seq)
        
        raise ValueError("FASTA文件中未找到序列")
    
    def get_sequence_from_pdb(self, pdb_file: str) -> str:
        """从PDB文件获取序列"""
        if not BIOPYTHON_AVAILABLE:
            raise ImportError("需要安装BioPython库")
        
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)
        
        # 获取第一个链的序列
        ppb = PPBuilder()
        for pp in ppb.build_peptides(structure):
            return str(pp.get_sequence())
        
        raise ValueError("PDB文件中未找到序列")
    
    def save_structures(self, structures: Dict[str, Dict], output_file: str):
        """保存二级结构信息到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(structures, f, ensure_ascii=False, indent=2)
    
    def load_structures(self, input_file: str) -> Dict[str, Dict]:
        """从文件加载二级结构信息"""
        with open(input_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_structure_summary(self, structures: Dict[str, Dict]) -> Dict:
        """获取二级结构统计摘要"""
        summary = {
            'total_elements': len(structures),
            'type_counts': {},
            'total_residues': 0,
            'average_length': 0
        }
        
        type_counts = {}
        total_length = 0
        
        for element_id, element_info in structures.items():
            ss_type = element_info['type']
            length = element_info['length']
            
            type_counts[ss_type] = type_counts.get(ss_type, 0) + 1
            total_length += length
        
        summary['type_counts'] = type_counts
        summary['total_residues'] = total_length
        summary['average_length'] = total_length / len(structures) if structures else 0
        
        return summary
