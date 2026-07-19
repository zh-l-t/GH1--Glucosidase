#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
蛋白质二级结构映射与共进化分析工具 - Web应用
Protein Secondary Structure Mapping and Co-evolution Analysis Tool - Web Application

功能: 提供Web界面进行蛋白质分析
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for
from werkzeug.utils import secure_filename
import uuid

# 导入分析模块
from secondary_structure_analyzer import SecondaryStructureAnalyzer
from coevolution_analyzer import CoevolutionAnalyzer
from structure_mapper import StructureMapper
from utils import setup_logging, create_sample_data

app = Flask(__name__)
app.secret_key = 'protein_analysis_secret_key_2024'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# 配置上传文件夹
UPLOAD_FOLDER = Path('uploads')
RESULTS_FOLDER = Path('results')
UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['RESULTS_FOLDER'] = str(RESULTS_FOLDER)

# 设置日志
logger = setup_logging(True)

# 全局变量存储当前任务状态
current_tasks = {}

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """处理文件上传"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有选择文件'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        # 生成唯一任务ID
        task_id = str(uuid.uuid4())
        task_dir = RESULTS_FOLDER / task_id
        task_dir.mkdir(exist_ok=True)
        
        # 保存上传的文件
        filename = secure_filename(file.filename)
        file_path = task_dir / filename
        file.save(str(file_path))
        
        # 获取分析参数
        analysis_type = request.form.get('analysis_type', 'pdb')
        coevolution_tool = request.form.get('coevolution_tool', 'psicov')
        database = request.form.get('database', 'uniprot')
        evalue = float(request.form.get('evalue', '1e-5'))
        iterations = int(request.form.get('iterations', '3'))
        
        # 初始化任务状态
        current_tasks[task_id] = {
            'status': 'uploaded',
            'file_path': str(file_path),
            'filename': filename,
            'analysis_type': analysis_type,
            'coevolution_tool': coevolution_tool,
            'database': database,
            'evalue': evalue,
            'iterations': iterations,
            'progress': 0,
            'start_time': datetime.now().isoformat(),
            'results': {}
        }
        
        logger.info(f"文件上传成功: {filename}, 任务ID: {task_id}")
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '文件上传成功，开始分析...'
        })
        
    except Exception as e:
        logger.error(f"文件上传失败: {str(e)}")
        return jsonify({'error': f'文件上传失败: {str(e)}'}), 500

@app.route('/analyze/<task_id>')
def analyze_protein(task_id):
    """执行蛋白质分析"""
    try:
        if task_id not in current_tasks:
            return jsonify({'error': '任务不存在'}), 404
        
        task = current_tasks[task_id]
        task['status'] = 'analyzing'
        task['progress'] = 10
        
        logger.info(f"开始分析任务: {task_id}")
        
        # 步骤1: 二级结构分析
        task['progress'] = 20
        structure_analyzer = SecondaryStructureAnalyzer()
        
        if task['analysis_type'] == 'pdb':
            secondary_structures = structure_analyzer.analyze_from_pdb(task['file_path'])
        else:
            secondary_structures = structure_analyzer.analyze_from_sequence(task['file_path'])
        
        # 保存二级结构结果
        structures_file = Path(task['file_path']).parent / "secondary_structures.json"
        structure_analyzer.save_structures(secondary_structures, structures_file)
        task['results']['secondary_structures'] = str(structures_file)
        task['progress'] = 40
        
        # 步骤2: 共进化分析
        task['progress'] = 50
        coevolution_analyzer = CoevolutionAnalyzer(
            tool=task['coevolution_tool'],
            database=task['database'],
            evalue=task['evalue'],
            iterations=task['iterations']
        )
        
        # 获取序列
        if task['analysis_type'] == 'pdb':
            sequence = structure_analyzer.get_sequence_from_pdb(task['file_path'])
        else:
            sequence = structure_analyzer.get_sequence_from_fasta(task['file_path'])
        
        # 执行共进化分析
        coevolution_matrix = coevolution_analyzer.analyze(sequence, Path(task['file_path']).parent)
        
        # 保存共进化矩阵
        matrix_file = Path(task['file_path']).parent / f"coevolution_matrix.csv"
        coevolution_analyzer.save_matrix(coevolution_matrix, matrix_file, 'csv')
        task['results']['coevolution_matrix'] = str(matrix_file)
        task['progress'] = 70
        
        # 步骤3: 结构映射
        task['progress'] = 80
        structure_mapper = StructureMapper()
        element_matrix = structure_mapper.map_to_elements(coevolution_matrix, secondary_structures)
        
        # 保存元件共进化矩阵
        element_file = Path(task['file_path']).parent / f"element_coevolution_matrix.csv"
        structure_mapper.save_element_matrix(element_matrix, element_file, 'csv')
        task['results']['element_matrix'] = str(element_file)
        
        # 生成可视化
        plot_file = Path(task['file_path']).parent / "coevolution_visualization.png"
        structure_mapper.create_visualization(element_matrix, secondary_structures, plot_file)
        task['results']['visualization'] = str(plot_file)
        
        # 生成分析报告
        report_file = Path(task['file_path']).parent / "analysis_report.txt"
        generate_analysis_report(secondary_structures, coevolution_matrix, element_matrix, report_file)
        task['results']['report'] = str(report_file)
        
        task['progress'] = 100
        task['status'] = 'completed'
        task['end_time'] = datetime.now().isoformat()
        
        logger.info(f"分析任务完成: {task_id}")
        
        return jsonify({
            'success': True,
            'message': '分析完成',
            'results': task['results']
        })
        
    except Exception as e:
        logger.error(f"分析失败: {str(e)}")
        task['status'] = 'failed'
        task['error'] = str(e)
        return jsonify({'error': f'分析失败: {str(e)}'}), 500

@app.route('/status/<task_id>')
def get_task_status(task_id):
    """获取任务状态"""
    if task_id not in current_tasks:
        return jsonify({'error': '任务不存在'}), 404
    
    task = current_tasks[task_id]
    return jsonify({
        'task_id': task_id,
        'status': task['status'],
        'progress': task['progress'],
        'results': task.get('results', {}),
        'error': task.get('error', ''),
        'start_time': task['start_time'],
        'end_time': task.get('end_time', '')
    })

@app.route('/results/<task_id>')
def view_results(task_id):
    """查看分析结果"""
    if task_id not in current_tasks:
        flash('任务不存在', 'error')
        return redirect(url_for('index'))
    
    task = current_tasks[task_id]
    if task['status'] != 'completed':
        flash('分析尚未完成', 'warning')
        return redirect(url_for('index'))
    
    # 加载结果数据
    try:
        with open(task['results']['secondary_structures'], 'r', encoding='utf-8') as f:
            secondary_structures = json.load(f)
        
        # 读取CSV文件
        import pandas as pd
        coevolution_matrix = pd.read_csv(task['results']['coevolution_matrix'], index_col=0)
        element_matrix = pd.read_csv(task['results']['element_matrix'], index_col=0)
        
        return render_template('results.html', 
                            task=task,
                            secondary_structures=secondary_structures,
                            coevolution_matrix=coevolution_matrix.to_dict(),
                            element_matrix=element_matrix.to_dict())
    
    except Exception as e:
        flash(f'加载结果失败: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/download/<task_id>/<file_type>')
def download_file(task_id, file_type):
    """下载结果文件"""
    if task_id not in current_tasks:
        return jsonify({'error': '任务不存在'}), 404
    
    task = current_tasks[task_id]
    if task['status'] != 'completed':
        return jsonify({'error': '分析尚未完成'}), 400
    
    file_mapping = {
        'structures': 'secondary_structures.json',
        'coevolution': 'coevolution_matrix.csv',
        'elements': 'element_coevolution_matrix.csv',
        'visualization': 'coevolution_visualization.png',
        'report': 'analysis_report.txt'
    }
    
    if file_type not in file_mapping:
        return jsonify({'error': '文件类型不存在'}), 400
    
    file_path = Path(task['results'][file_type])
    if not file_path.exists():
        return jsonify({'error': '文件不存在'}), 404
    
    return send_file(str(file_path), as_attachment=True)

@app.route('/sample_data')
def create_sample_data():
    """创建示例数据"""
    try:
        sample_dir = RESULTS_FOLDER / 'sample_data'
        sample_dir.mkdir(exist_ok=True)
        
        sample_files = create_sample_data(sample_dir)
        
        return jsonify({
            'success': True,
            'message': '示例数据创建成功',
            'files': {k: str(v) for k, v in sample_files.items()}
        })
        
    except Exception as e:
        logger.error(f"创建示例数据失败: {str(e)}")
        return jsonify({'error': f'创建示例数据失败: {str(e)}'}), 500

def generate_analysis_report(secondary_structures, coevolution_matrix, element_matrix, output_file):
    """生成分析报告"""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("蛋白质二级结构映射与共进化分析报告\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("1. 二级结构分析结果\n")
            f.write("-" * 30 + "\n")
            for element_id, info in secondary_structures.items():
                f.write(f"{element_id}: {info['type']} (残基 {info['start']}-{info['end']})\n")
            f.write(f"\n总计: {len(secondary_structures)} 个二级结构元件\n\n")
            
            f.write("2. 残基共进化矩阵统计\n")
            f.write("-" * 30 + "\n")
            import numpy as np
            matrix_array = np.array(coevolution_matrix)
            f.write(f"矩阵维度: {matrix_array.shape}\n")
            f.write(f"平均得分: {np.mean(matrix_array):.4f}\n")
            f.write(f"最大得分: {np.max(matrix_array):.4f}\n")
            f.write(f"最小得分: {np.min(matrix_array):.4f}\n\n")
            
            f.write("3. 二级结构元件共进化分析\n")
            f.write("-" * 30 + "\n")
            for element1 in element_matrix:
                for element2 in element_matrix[element1]:
                    score = element_matrix[element1][element2]
                    f.write(f"{element1} - {element2}: {score:.4f}\n")
            
    except Exception as e:
        logger.error(f"生成报告失败: {str(e)}")

if __name__ == '__main__':
    logger.info("启动蛋白质分析Web应用...")
    app.run(debug=True, host='0.0.0.0', port=5000)






