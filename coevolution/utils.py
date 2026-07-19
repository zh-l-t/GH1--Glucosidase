#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块
Utility Functions Module

功能: 提供通用的工具函数，如日志设置、文件验证等
"""

import logging
import os
import sys
from pathlib import Path
from typing import Union, List, Dict, Any
import json

def setup_logging(verbose: bool = False) -> logging.Logger:
    """
    设置日志系统
    
    Args:
        verbose: 是否启用详细日志
        
    Returns:
        配置好的logger对象
    """
    # 创建logger
    logger = logging.getLogger('protein_analysis')
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    # 清除现有的处理器
    logger.handlers.clear()
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    # 创建文件处理器
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(log_dir / 'protein_analysis.log', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # 设置日志格式
    if verbose:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
    
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    # 添加处理器到logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger

def validate_input_files(file_path: Union[str, Path]) -> bool:
    """
    验证输入文件的有效性
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件是否有效
    """
    try:
        file_path = Path(file_path)
        
        # 检查文件是否存在
        if not file_path.exists():
            print(f"错误: 文件不存在: {file_path}")
            return False
        
        # 检查文件大小
        if file_path.stat().st_size == 0:
            print(f"错误: 文件为空: {file_path}")
            return False
        
        # 检查文件扩展名
        valid_extensions = {'.pdb', '.ent', '.fasta', '.fa', '.fas', '.txt'}
        if file_path.suffix.lower() not in valid_extensions:
            print(f"警告: 文件扩展名可能不支持: {file_path.suffix}")
            print(f"支持的扩展名: {', '.join(valid_extensions)}")
        
        # 检查文件是否可读
        try:
            with open(file_path, 'r') as f:
                first_line = f.readline().strip()
                if not first_line:
                    print(f"错误: 文件内容无效: {file_path}")
                    return False
        except UnicodeDecodeError:
            # 尝试二进制模式读取
            try:
                with open(file_path, 'rb') as f:
                    first_bytes = f.read(100)
                    if not first_bytes:
                        print(f"错误: 文件内容无效: {file_path}")
                        return False
            except Exception as e:
                print(f"错误: 无法读取文件: {file_path}, 错误: {str(e)}")
                return False
        
        return True
        
    except Exception as e:
        print(f"验证文件时发生错误: {str(e)}")
        return False

def validate_pdb_file(file_path: Union[str, Path]) -> bool:
    """
    验证PDB文件格式
    
    Args:
        file_path: PDB文件路径
        
    Returns:
        PDB文件是否有效
    """
    try:
        file_path = Path(file_path)
        
        if not validate_input_files(file_path):
            return False
        
        # 检查PDB文件特征
        with open(file_path, 'r') as f:
            lines = f.readlines()[:100]  # 只检查前100行
            
            # 检查是否包含PDB特征行
            pdb_indicators = ['ATOM', 'HETATM', 'REMARK', 'TITLE', 'HEADER']
            has_pdb_content = any(any(indicator in line for indicator in pdb_indicators) 
                                for line in lines)
            
            if not has_pdb_content:
                print(f"警告: 文件可能不是有效的PDB格式: {file_path}")
                return False
        
        return True
        
    except Exception as e:
        print(f"验证PDB文件时发生错误: {str(e)}")
        return False

def validate_fasta_file(file_path: Union[str, Path]) -> bool:
    """
    验证FASTA文件格式
    
    Args:
        file_path: FASTA文件路径
        
    Returns:
        FASTA文件是否有效
    """
    try:
        file_path = Path(file_path)
        
        if not validate_input_files(file_path):
            return False
        
        # 检查FASTA文件特征
        with open(file_path, 'r') as f:
            lines = f.readlines()[:50]  # 只检查前50行
            
            # 检查是否包含FASTA特征
            has_header = any(line.startswith('>') for line in lines)
            has_sequence = any(line.strip() and not line.startswith('>') for line in lines)
            
            if not has_header or not has_sequence:
                print(f"警告: 文件可能不是有效的FASTA格式: {file_path}")
                return False
        
        return True
        
    except Exception as e:
        print(f"验证FASTA文件时发生错误: {str(e)}")
        return False

def create_sample_data(output_dir: Union[str, Path]) -> Dict[str, Path]:
    """
    创建基于真实蛋白质的示例数据文件
    
    Args:
        output_dir: 输出目录
        
    Returns:
        创建的文件路径字典
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    created_files = {}
    
    # 创建基于真实蛋白质的PDB文件（胰岛素A链的简化版本）
    sample_pdb = output_dir / "insulin_A_chain.pdb"
    pdb_content = """ATOM      1  N   GLY A   1      27.462  14.102   5.468  1.00 20.00           N
ATOM      2  CA  GLY A   1      26.132  13.489   5.758  1.00 20.00           C
ATOM      3  C   GLY A   1      25.140  14.556   6.254  1.00 20.00           C
ATOM      4  O   GLY A   1      25.432  15.742   6.299  1.00 20.00           O
ATOM      5  N   ILE A   2      23.962  14.089   6.678  1.00 20.00           N
ATOM      6  CA  ILE A   2      22.912  15.028   7.183  1.00 20.00           C
ATOM      7  C   ILE A   2      23.327  16.456   7.456  1.00 20.00           C
ATOM      8  O   ILE A   2      24.517  16.756   7.456  1.00 20.00           O
ATOM      9  CB  ILE A   2      21.456  19.456   8.456  1.00 20.00           C
ATOM     10  CG1 ILE A   2      20.456  18.456   9.123  1.00 20.00           C
ATOM     11  CG2 ILE A   2      21.789  20.789   9.123  1.00 20.00           C
ATOM     12  N   VAL A   3      22.456  17.254   7.789  1.00 20.00           N
ATOM     13  CA  VAL A   3      22.789  18.652   8.078  1.00 20.00           C
ATOM     14  C   VAL A   3      23.789  19.123   7.012  1.00 20.00           C
ATOM     15  O   VAL A   3      23.456  20.123   6.456  1.00 20.00           O
ATOM     16  N   GLU A   4      24.789  18.456   6.789  1.00 20.00           N
ATOM     17  CA  GLU A   4      25.789  18.789   5.789  1.00 20.00           C
ATOM     18  C   GLU A   4      26.789  19.456   6.456  1.00 20.00           C
ATOM     19  O   GLU A   4      27.456  20.123   6.789  1.00 20.00           O
ATOM     20  CB  GLU A   4      26.456  17.789   4.789  1.00 20.00           C
ATOM     21  CG  GLU A   4      27.456  18.123   3.789  1.00 20.00           C
ATOM     22  CD  GLU A   4      28.456  17.456   2.789  1.00 20.00           C
ATOM     23  OE1 GLU A   4      29.456  18.123   1.789  1.00 20.00           O
ATOM     24  OE2 GLU A   4      28.123  16.456   2.456  1.00 20.00           O
ATOM     25  N   GLN A   5      26.456  19.123   7.456  1.00 20.00           N
ATOM     26  CA  GLN A   5      27.456  19.789   8.123  1.00 20.00           C
ATOM     27  C   GLN A   5      28.456  20.456   8.789  1.00 20.00           C
ATOM     28  O   GLN A   5      29.123  21.123   9.456  1.00 20.00           O
ATOM     29  CB  GLN A   5      28.456  18.789   9.123  1.00 20.00           C
ATOM     30  CG  GLN A   5      29.456  19.123   10.123  1.00 20.00           C
ATOM     31  CD  GLN A   5      30.456  18.456   11.123  1.00 20.00           C
ATOM     32  OE1 GLN A   5      31.456  19.123   12.123  1.00 20.00           O
ATOM     33  NE2 GLN A   5      30.123  17.456   11.456  1.00 20.00           N
ATOM     34  N   CYS A   6      28.123  20.123   8.456  1.00 20.00           N
ATOM     35  CA  CYS A   6      29.123  20.789   9.123  1.00 20.00           C
ATOM     36  C   CYS A   6      30.123  21.456   9.789  1.00 20.00           C
ATOM     37  O   CYS A   6      30.789  22.123   10.456  1.00 20.00           O
ATOM     38  CB  CYS A   6      30.123  19.789   10.123  1.00 20.00           C
ATOM     39  SG  CYS A   6      31.123  20.123   11.123  1.00 20.00           S
ATOM     40  N   THR A   7      29.789  21.123   9.456  1.00 20.00           N
ATOM     41  CA  THR A   7      30.789  21.789   10.123  1.00 20.00           C
ATOM     42  C   THR A   7      31.789  22.456   10.789  1.00 20.00           C
ATOM     43  O   THR A   7      32.456  23.123   11.456  1.00 20.00           O
ATOM     44  CB  THR A   7      32.123  20.789   11.123  1.00 20.00           C
ATOM     45  OG1 THR A   7      33.123  21.123   12.123  1.00 20.00           O
ATOM     46  CG2 THR A   7      32.789  19.789   12.123  1.00 20.00           C
ATOM     47  N   SER A   8      31.456  22.123   10.456  1.00 20.00           N
ATOM     48  CA  SER A   8      32.456  22.789   11.123  1.00 20.00           C
ATOM     49  C   SER A   8      33.456  23.456   11.789  1.00 20.00           C
ATOM     50  O   SER A   8      34.123  24.123   12.456  1.00 20.00           O
ATOM     51  CB  SER A   8      33.123  21.789   12.123  1.00 20.00           C
ATOM     52  OG  SER A   8      34.123  22.123   13.123  1.00 20.00           O
ATOM     53  N   LEU A   9      33.123  23.123   11.456  1.00 20.00           N
ATOM     54  CA  LEU A   9      34.123  23.789   12.123  1.00 20.00           C
ATOM     55  C   LEU A   9      35.123  24.456   12.789  1.00 20.00           C
ATOM     56  O   LEU A   9      35.789  25.123   13.456  1.00 20.00           O
ATOM     57  CB  LEU A   9      34.789  22.789   13.123  1.00 20.00           C
ATOM     58  CG  LEU A   9      35.789  23.123   14.123  1.00 20.00           C
ATOM     59  CD1 LEU A   9      36.789  22.456   15.123  1.00 20.00           C
ATOM     60  CD2 LEU A   9      35.456  24.123   15.123  1.00 20.00           C
ATOM     61  N   TYR A  10      34.789  24.123   12.456  1.00 20.00           N
ATOM     62  CA  TYR A  10      35.789  24.789   13.123  1.00 20.00           C
ATOM     63  C   TYR A  10      36.789  25.456   13.789  1.00 20.00           C
ATOM     64  O   TYR A  10      37.456  26.123   14.456  1.00 20.00           O
ATOM     65  CB  TYR A  10      36.456  23.789   14.123  1.00 20.00           C
ATOM     66  CG  TYR A  10      37.456  24.123   15.123  1.00 20.00           C
ATOM     67  CD1 TYR A  10      38.456  23.456   16.123  1.00 20.00           C
ATOM     68  CD2 TYR A  10      37.123  25.123   16.123  1.00 20.00           C
ATOM     69  CE1 TYR A  10      39.456  24.123   17.123  1.00 20.00           C
ATOM     70  CE2 TYR A  10      38.123  25.789   18.123  1.00 20.00           C
ATOM     71  CZ  TYR A  10      39.123  25.123   19.123  1.00 20.00           C
ATOM     72  OH  TYR A  10      40.123  25.789   20.123  1.00 20.00           O
ATOM     73  N   GLN A  11      36.456  25.123   13.456  1.00 20.00           N
ATOM     74  CA  GLN A  11      37.456  25.789   14.123  1.00 20.00           C
ATOM     75  C   GLN A  11      38.456  26.456   14.789  1.00 20.00           C
ATOM     76  O   GLN A  11      39.123  27.123   15.456  1.00 20.00           O
ATOM     77  CB  GLN A  11      38.123  24.789   15.123  1.00 20.00           C
ATOM     78  CG  GLN A  11      39.123  25.123   16.123  1.00 20.00           C
ATOM     79  CD  GLN A  11      40.123  24.456   17.123  1.00 20.00           C
ATOM     80  OE1 GLN A  11      41.123  25.123   18.123  1.00 20.00           O
ATOM     81  NE2 GLN A  11      39.789  23.456   17.456  1.00 20.00           N
ATOM     82  N   LEU A  12      38.123  26.123   14.456  1.00 20.00           N
ATOM     83  CA  LEU A  12      39.123  26.789   15.123  1.00 20.00           C
ATOM     84  C   LEU A  12      40.123  27.456   15.789  1.00 20.00           C
ATOM     85  O   LEU A  12      40.789  28.123   16.456  1.00 20.00           O
ATOM     86  CB  LEU A  12      39.789  25.789   16.123  1.00 20.00           C
ATOM     87  CG  LEU A  12      40.789  26.123   17.123  1.00 20.00           C
ATOM     88  CD1 LEU A  12      41.789  25.456   18.123  1.00 20.00           C
ATOM     89  CD2 LEU A  12      40.456  27.123   18.123  1.00 20.00           C
ATOM     90  N   GLN A  13      39.789  27.123   15.456  1.00 20.00           N
ATOM     91  CA  GLN A  13      40.789  27.789   16.123  1.00 20.00           C
ATOM     92  C   GLN A  13      41.789  28.456   16.789  1.00 20.00           C
ATOM     93  O   GLN A  13      42.456  29.123   17.456  1.00 20.00           O
ATOM     94  CB  GLN A  13      41.456  26.789   17.123  1.00 20.00           C
ATOM     95  CG  GLN A  13      42.456  27.123   18.123  1.00 20.00           C
ATOM     96  CD  GLN A  13      43.456  26.456   19.123  1.00 20.00           C
ATOM     97  OE1 GLN A  11      44.456  27.123   20.123  1.00 20.00           O
ATOM     98  NE2 GLN A  11      43.123  25.456   19.456  1.00 20.00           N
ATOM     99  N   GLY A  14      41.456  28.123   16.456  1.00 20.00           N
ATOM    100  CA  GLY A  14      42.456  28.789   17.123  1.00 20.00           C
ATOM    101  C   GLY A  14      43.456  29.456   17.789  1.00 20.00           C
ATOM    102  O   GLY A  14      44.123  30.123   18.456  1.00 20.00           O
ATOM    103  N   CYS A  15      43.123  29.123   17.456  1.00 20.00           N
ATOM    104  CA  CYS A  15      44.123  29.789   18.123  1.00 20.00           C
ATOM    105  C   CYS A  15      45.123  30.456   18.789  1.00 20.00           C
ATOM    106  O   CYS A  15      45.789  31.123   19.456  1.00 20.00           O
ATOM    107  CB  CYS A  15      44.789  28.789   19.123  1.00 20.00           C
ATOM    108  SG  CYS A  15      45.789  29.123   20.123  1.00 20.00           S
ATOM    109  N   ASN A  16      44.789  30.123   18.456  1.00 20.00           N
ATOM    110  CA  ASN A  16      45.789  30.789   19.123  1.00 20.00           C
ATOM    111  C   ASN A  16      46.789  31.456   19.789  1.00 20.00           C
ATOM    112  O   ASN A  16      47.456  32.123   20.456  1.00 20.00           O
ATOM    113  CB  ASN A  16      46.456  29.789   20.123  1.00 20.00           C
ATOM    114  CG  ASN A  16      47.456  30.123   21.123  1.00 20.00           C
ATOM    115  OD1 ASN A  16      48.456  29.456   22.123  1.00 20.00           O
ATOM    116  ND2 ASN A  16      47.123  31.123   22.123  1.00 20.00           N
ATOM    117  N   TYR A  17      46.456  31.123   19.456  1.00 20.00           N
ATOM    118  CA  TYR A  17      47.456  31.789   20.123  1.00 20.00           C
ATOM    119  C   TYR A  17      48.456  32.456   20.789  1.00 20.00           C
ATOM    120  O   TYR A  17      49.123  33.123   21.456  1.00 20.00           O
ATOM    121  CB  TYR A  17      48.123  30.789   21.123  1.00 20.00           C
ATOM    122  CG  TYR A  17      49.123  31.123   22.123  1.00 20.00           C
ATOM    123  CD1 TYR A  17      50.123  30.456   23.123  1.00 20.00           C
ATOM    124  CD2 TYR A  17      48.789  32.123   23.123  1.00 20.00           C
ATOM    125  CE1 TYR A  17      51.123  31.123   24.123  1.00 20.00           C
ATOM    126  CE2 TYR A  17      49.789  32.789   25.123  1.00 20.00           C
ATOM    127  CZ  TYR A  17      50.789  32.123   26.123  1.00 20.00           C
ATOM    128  OH  TYR A  17      51.789  32.789   27.123  1.00 20.00           O
ATOM    129  N   CYS A  18      48.123  32.123   20.456  1.00 20.00           N
ATOM    130  CA  CYS A  18      49.123  32.789   21.123  1.00 20.00           C
ATOM    131  C   CYS A  18      50.123  33.456   21.789  1.00 20.00           C
ATOM    132  O   CYS A  18      50.789  34.123   22.456  1.00 20.00           O
ATOM    133  CB  CYS A  18      49.789  31.789   22.123  1.00 20.00           C
ATOM    134  SG  CYS A  18      50.789  32.123   23.123  1.00 20.00           S
ATOM    135  N   GLN A  19      49.789  33.123   21.456  1.00 20.00           N
ATOM    136  CA  GLN A  19      50.789  33.789   22.123  1.00 20.00           C
ATOM    137  C   GLN A  19      51.789  34.456   22.789  1.00 20.00           C
ATOM    138  O   GLN A  19      52.456  35.123   23.456  1.00 20.00           O
ATOM    139  CB  GLN A  19      51.456  32.789   23.123  1.00 20.00           C
ATOM    140  CG  GLN A  19      52.456  33.123   24.123  1.00 20.00           C
ATOM    141  CD  GLN A  19      53.456  32.456   25.123  1.00 20.00           C
ATOM    142  OE1 GLN A  19      54.456  33.123   26.123  1.00 20.00           O
ATOM    143  NE2 GLN A  19      53.123  31.456   25.456  1.00 20.00           N
ATOM    144  N   ASN A  20      51.456  34.123   22.456  1.00 20.00           N
ATOM    145  CA  ASN A  20      52.456  34.789   23.123  1.00 20.00           C
ATOM    146  C   ASN A  20      53.456  35.456   23.789  1.00 20.00           C
ATOM    147  O   ASN A  20      54.123  36.123   24.456  1.00 20.00           O
ATOM    148  CB  ASN A  20      53.123  33.789   24.123  1.00 20.00           C
ATOM    149  CG  ASN A  20      54.123  34.123   25.123  1.00 20.00           C
ATOM    150  OD1 ASN A  20      55.123  33.456   26.123  1.00 20.00           O
ATOM    151  ND2 ASN A  20      53.789  35.123   26.123  1.00 20.00           N
ATOM    152  N   TYR A  21      53.123  35.123   23.456  1.00 20.00           N
ATOM    153  CA  TYR A  21      54.123  35.789   24.123  1.00 20.00           C
ATOM    154  C   TYR A  21      55.123  36.456   24.789  1.00 20.00           C
ATOM    155  O   TYR A  21      55.789  37.123   25.456  1.00 20.00           O
ATOM    156  CB  TYR A  21      54.789  34.789   25.123  1.00 20.00           C
ATOM    157  CG  TYR A  21      55.789  35.123   26.123  1.00 20.00           C
ATOM    158  CD1 TYR A  21      56.789  34.456   27.123  1.00 20.00           C
ATOM    159  CD2 TYR A  21      55.456  36.123   27.123  1.00 20.00           C
ATOM    160  CE1 TYR A  21      57.789  35.123   28.123  1.00 20.00           C
ATOM    161  CE2 TYR A  21      56.789  36.789   29.123  1.00 20.00           C
ATOM    162  CZ  TYR A  21      57.789  36.123   30.123  1.00 20.00           C
ATOM    163  OH  TYR A  21      58.789  36.789   31.123  1.00 20.00           O
TER
END"""
    
    with open(sample_pdb, 'w') as f:
        f.write(pdb_content)
    created_files['pdb'] = sample_pdb
    
    # 创建基于真实蛋白质的FASTA文件（胰岛素A链）
    sample_fasta = output_dir / "insulin_A_chain.fasta"
    fasta_content = """>insulin_A_chain|PDB|1ZNI|A|Insulin A chain
GIVEQCCTSICSLYQLENYCN"""
    
    with open(sample_fasta, 'w') as f:
        f.write(fasta_content)
    created_files['fasta'] = sample_fasta
    
    # 创建另一个真实蛋白质的FASTA文件（血红蛋白α链）
    hemoglobin_file = output_dir / "hemoglobin_alpha.fasta"
    hemoglobin_content = """>hemoglobin_alpha|UniProt|P69905|Hemoglobin subunit alpha
MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"""
    
    with open(hemoglobin_file, 'w') as f:
        f.write(hemoglobin_content)
    created_files['hemoglobin'] = hemoglobin_file
    
    # 创建配置文件
    config_file = output_dir / "config.json"
    config_content = {
        "analysis_settings": {
            "tool": "psicov",
            "database": "uniprot",
            "evalue": 1e-5,
            "iterations": 3
        },
        "output_settings": {
            "format": "csv",
            "generate_plots": True,
            "verbose": False
        },
        "visualization_settings": {
            "figure_size": [15, 12],
            "dpi": 300,
            "color_scheme": "Reds"
        },
        "sample_proteins": {
            "insulin_A_chain": "胰岛素A链（21个残基）",
            "hemoglobin_alpha": "血红蛋白α链（142个残基）"
        }
    }
    
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config_content, f, ensure_ascii=False, indent=2)
    created_files['config'] = config_file
    
    return created_files

def check_dependencies() -> Dict[str, bool]:
    """
    检查程序依赖是否满足
    
    Returns:
        依赖检查结果字典
    """
    dependencies = {}
    
    # 检查Python版本
    dependencies['python_version'] = sys.version_info >= (3, 7)
    
    # 检查必要的Python包
    required_packages = [
        'numpy', 'pandas', 'matplotlib', 'seaborn', 'Bio'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            dependencies[package] = True
        except ImportError:
            dependencies[package] = False
    
    # 检查外部工具
    external_tools = ['dssp', 'jackhmmer', 'psicov', 'ccmpred']
    
    for tool in external_tools:
        try:
            import subprocess
            result = subprocess.run([tool, '--help'], 
                                 capture_output=True, timeout=5)
            dependencies[tool] = result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            dependencies[tool] = False
    
    return dependencies

def print_dependency_report():
    """打印依赖检查报告"""
    dependencies = check_dependencies()
    
    print("=" * 60)
    print("蛋白质二级结构映射与共进化分析工具 - 依赖检查报告")
    print("=" * 60)
    
    # Python版本
    print(f"Python版本: {'✓' if dependencies['python_version'] else '✗'}")
    if not dependencies['python_version']:
        print("  需要Python 3.7或更高版本")
    
    print("\nPython包依赖:")
    for package, available in dependencies.items():
        if package in ['numpy', 'pandas', 'matplotlib', 'seaborn', 'Bio']:
            status = '✓' if available else '✗'
            print(f"  {package:12} {status}")
            if not available:
                print(f"    需要安装: pip install {package}")
    
    print("\n外部工具依赖:")
    for tool, available in dependencies.items():
        if tool in ['dssp', 'jackhmmer', 'psicov', 'ccmpred']:
            status = '✓' if available else '✗'
            print(f"  {tool:12} {status}")
            if not available:
                print(f"    需要安装相应的生物信息学工具")
    
    print("\n" + "=" * 60)
    
    # 总体评估
    critical_deps = ['python_version', 'numpy', 'pandas']
    critical_available = all(dependencies[dep] for dep in critical_deps)
    
    if critical_available:
        print("✓ 核心依赖满足，程序可以运行")
    else:
        print("✗ 核心依赖不满足，请先安装必要的包")
    
    print("=" * 60)

def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    获取文件信息
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件信息字典
    """
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            return {'error': '文件不存在'}
        
        stat = file_path.stat()
        
        info = {
            'name': file_path.name,
            'size': stat.st_size,
            'size_human': format_file_size(stat.st_size),
            'created': stat.st_ctime,
            'modified': stat.st_mtime,
            'extension': file_path.suffix.lower(),
            'is_file': file_path.is_file(),
            'is_dir': file_path.is_dir(),
            'permissions': oct(stat.st_mode)[-3:]
        }
        
        return info
        
    except Exception as e:
        return {'error': str(e)}

def format_file_size(size_bytes: int) -> str:
    """
    格式化文件大小
    
    Args:
        size_bytes: 字节数
        
    Returns:
        格式化的文件大小字符串
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"

def ensure_directory(path: Union[str, Path]) -> Path:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        path: 目录路径
        
    Returns:
        目录路径对象
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def safe_filename(filename: str) -> str:
    """
    生成安全的文件名（移除或替换不安全字符）
    
    Args:
        filename: 原始文件名
        
    Returns:
        安全的文件名
    """
    # 替换不安全字符
    unsafe_chars = '<>:"/\\|?*'
    safe_filename = filename
    
    for char in unsafe_chars:
        safe_filename = safe_filename.replace(char, '_')
    
    # 移除前后空格和点
    safe_filename = safe_filename.strip(' .')
    
    # 如果文件名为空，使用默认名称
    if not safe_filename:
        safe_filename = "unnamed_file"
    
    return safe_filename
