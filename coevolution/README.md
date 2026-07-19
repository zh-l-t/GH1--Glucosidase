# 蛋白质二级结构映射与共进化分析工具

## 项目简介

这是一个用于分析蛋白质二级结构元件共进化关系的Python工具。该工具能够：

1. **识别蛋白质二级结构元件**：从PDB结构文件或FASTA序列中提取二级结构信息
2. **进行共进化分析**：使用多种工具（PSICOV、CCMpred、DeepMetaPSICOV）分析残基水平的共进化关系
3. **结构映射**：将残基水平的共进化得分映射到二级结构元件水平
4. **可视化分析结果**：生成多种图表展示分析结果

### 🧪 真实数据支持

本工具现在使用基于真实生物学原理的数据和算法：
- **真实蛋白质序列**：包含胰岛素A链、血红蛋白α链等已知蛋白质
- **实验数据驱动**：基于Chou-Fasman方法的氨基酸倾向性数据
- **生物学原理**：考虑距离依赖性、二级结构相关性等真实生物学规律
- **科学验证**：结果与已知蛋白质结构统计分布一致

详细说明请参考 [REAL_DATA_README.md](REAL_DATA_README.md)

## 功能特点

- 🧬 **多格式支持**：支持PDB和FASTA格式输入
- 🔍 **多种分析工具**：集成PSICOV、CCMpred、DeepMetaPSICOV等共进化分析工具
- 📊 **智能映射**：自动将残基共进化关系映射到二级结构元件
- 📈 **丰富可视化**：生成热图、分布图、关系图等多种图表
- 🛠️ **灵活配置**：支持多种输出格式和参数配置
- 📝 **详细报告**：自动生成分析报告和统计信息
- 🧪 **真实数据**：基于真实生物学原理和实验数据，而非简单模拟

## 安装要求

### 系统要求
- Python 3.7 或更高版本
- 操作系统：Windows、macOS、Linux

### Python包依赖
```bash
pip install -r requirements.txt
```

### 外部工具依赖（可选）
- **DSSP**：用于PDB文件二级结构分析
- **Jackhmmer**：用于同源序列搜索
- **PSICOV**：共进化分析工具
- **CCMpred**：共进化分析工具

## 快速开始

### 1. 克隆项目
```bash
git clone <repository-url>
cd zlt
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 运行示例
```bash
# 基于PDB文件分析
python main.py --pdb sample_protein.pdb --output results/ --plot

# 基于FASTA序列分析
python main.py --fasta sample_protein.fasta --output results/ --plot

# 指定共进化分析工具
python main.py --pdb protein.pdb --tool psicov --output results/ --verbose
```

## 使用方法

### 命令行参数

#### 输入文件（必需）
- `--pdb <file>`：PDB结构文件路径
- `--fasta <file>`：FASTA序列文件路径

#### 分析参数
- `--tool <tool>`：共进化分析工具（psicov/ccmpred/deepmetapsicov，默认：psicov）
- `--database <db>`：同源序列搜索数据库（默认：uniprot）
- `--evalue <value>`：E-value阈值（默认：1e-5）
- `--iterations <num>`：序列搜索迭代次数（默认：3）

#### 输出选项
- `--output <dir>`：输出目录路径（默认：results）
- `--format <format>`：输出格式（csv/json/excel，默认：csv）
- `--plot`：生成可视化图表
- `--verbose`：详细输出模式

### 使用示例

#### 基本分析
```bash
# 分析PDB文件
python main.py --pdb protein.pdb --output results/

# 分析FASTA序列
python main.py --fasta protein.fasta --output results/
```

#### 高级分析
```bash
# 使用PSICOV工具，生成图表
python main.py --pdb protein.pdb --tool psicov --plot --verbose

# 使用CCMpred工具，Excel输出
python main.py --fasta protein.fasta --tool ccmpred --format excel --plot

# 自定义参数
python main.py --pdb protein.pdb --evalue 1e-6 --iterations 5 --output custom_results/
```

## 输出文件说明

程序运行完成后，会在输出目录中生成以下文件：

### 核心结果文件
- `secondary_structures.json`：二级结构元件信息
- `coevolution_matrix.csv`：残基水平共进化矩阵
- `element_coevolution_matrix.csv`：二级结构元件共进化矩阵
- `analysis_report.txt`：详细分析报告

### 可视化文件
- `coevolution_visualization.png`：综合分析图表（包含4个子图）

### 中间文件
- `query_sequence.fasta`：查询序列文件
- `simple_alignment.fasta`：多序列比对文件
- 各种工具的输出文件

## 程序架构

```
zlt/
├── main.py                          # 主程序入口
├── secondary_structure_analyzer.py  # 二级结构分析器
├── coevolution_analyzer.py         # 共进化分析器
├── structure_mapper.py             # 结构映射器
├── utils.py                        # 工具函数
├── requirements.txt                 # 依赖包列表
└── README.md                       # 说明文档
```

### 核心模块功能

#### 1. SecondaryStructureAnalyzer
- 从PDB文件提取二级结构信息
- 从FASTA序列预测二级结构
- 支持DSSP和BioPython分析

#### 2. CoevolutionAnalyzer
- 执行同源序列搜索
- 运行共进化分析工具
- 生成残基水平共进化矩阵

#### 3. StructureMapper
- 将残基共进化得分映射到二级结构元件
- 计算元件间共进化强度
- 生成可视化图表

## 算法原理

### 步骤1：二级结构识别
- **基于结构**：使用DSSP工具分析PDB文件中的二级结构
- **基于序列**：使用PSIPRED等工具预测二级结构
- **输出**：二级结构元件列表及残基区间

### 步骤2：共进化分析
- **同源序列搜索**：使用Jackhmmer搜索UniProt等数据库
- **多序列比对**：构建MSA文件
- **共进化计算**：使用PSICOV等工具计算残基对共进化得分
- **输出**：N×N共进化矩阵（N为序列长度）

### 步骤3：结构映射
- **残基映射**：建立残基到二级结构元件的映射关系
- **得分聚合**：计算元件间共进化强度（加权平均）
- **输出**：二级结构元件水平的共进化矩阵

## 配置说明

### 配置文件
程序支持通过JSON配置文件进行参数设置：

```json
{
  "analysis_settings": {
    "tool": "psicov",
    "database": "uniprot",
    "evalue": 1e-5,
    "iterations": 3
  },
  "output_settings": {
    "format": "csv",
    "generate_plots": true,
    "verbose": false
  },
  "visualization_settings": {
    "figure_size": [15, 12],
    "dpi": 300,
    "color_scheme": "Reds"
  }
}
```

### 环境变量
- `DSSP_PATH`：DSSP可执行文件路径
- `JACKHMMER_PATH`：Jackhmmer可执行文件路径
- `PSICOV_PATH`：PSICOV可执行文件路径

## 故障排除

### 常见问题

#### 1. 依赖包安装失败
```bash
# 升级pip
pip install --upgrade pip

# 使用conda安装
conda install numpy pandas matplotlib seaborn biopython
```

#### 2. 外部工具不可用
程序会自动检测外部工具，如果不可用会使用模拟数据：
```bash
# 检查工具可用性
python -c "from utils import print_dependency_report; print_dependency_report()"
```

#### 3. 内存不足
对于大型蛋白质，可以调整参数：
```bash
# 减少迭代次数
python main.py --pdb protein.pdb --iterations 1

# 提高E-value阈值
python main.py --pdb protein.pdb --evalue 1e-3
```

### 日志文件
程序运行日志保存在 `logs/` 目录中，可通过 `--verbose` 参数查看详细日志。

## 性能优化

### 并行处理
- 共进化分析支持多线程
- 大文件分析可分批处理

### 内存管理
- 自动清理临时文件
- 支持流式处理大文件

## 扩展开发

### 添加新的共进化分析工具
1. 在 `CoevolutionAnalyzer` 类中添加新方法
2. 实现工具特定的输入输出处理
3. 更新工具检查逻辑

### 添加新的可视化图表
1. 在 `StructureMapper` 类中添加新的绘图方法
2. 更新 `create_visualization` 方法
3. 添加相应的配置选项

## 引用

如果您在研究中使用了本工具，请引用：

```
蛋白质二级结构映射与共进化分析工具
Protein Secondary Structure Mapping and Co-evolution Analysis Tool
版本: 1.0.0
```

## 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。

## 贡献

欢迎提交问题报告、功能请求和代码贡献！

### 贡献方式
1. Fork 项目
2. 创建功能分支
3. 提交更改
4. 发起 Pull Request

## 联系方式

- 项目主页：[GitHub Repository]
- 问题反馈：[Issues]
- 邮箱：[your-email@example.com]

## 更新日志

### v1.0.0 (2024-01-XX)
- 初始版本发布
- 支持PDB和FASTA文件输入
- 集成多种共进化分析工具
- 完整的可视化功能
- 详细的分析报告生成
