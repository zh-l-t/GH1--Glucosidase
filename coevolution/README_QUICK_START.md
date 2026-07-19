## zlt 目录快速说明

本目录提供“二级结构映射 + 共进化分析 + Web 可视化”的完整工作流：
- 命令行主程序：`main.py`
- Web 应用：`app.py` / `run_web_app.py`（配套脚本 `start_web_app.*`）
- 真实数据流程与示例：`REAL_DATA_README.md`、`test_real_data.*`

推荐先按“快速开始（Web）”体验端到端可视化，再根据需要切换到命令行批量分析。

### 环境准备

```bash
cd zlt
pip install -r requirements.txt
```

Python 3.8+ 建议。若使用外部工具（DSSP、Jackhmmer、PSICOV/CCMpred），请按 `README.md` 的“外部工具依赖”配置。

### 快速开始（Web 应用）

```bash
# Windows
start_web_app.bat

# macOS / Linux
chmod +x start_web_app.sh
./start_web_app.sh

# 或直接运行
python run_web_app.py
```

启动后访问 `http://localhost:5000`：
- 上传 `.pdb` 或 `.fasta` 文件
- 选择共进化工具（PSICOV/CCMpred/DeepMetaPSICOV）与参数
- 查看并下载 `secondary_structures.json`、`coevolution_matrix.csv`、`element_coevolution_matrix.csv`、`coevolution_visualization.png`、`analysis_report.txt`

界面与操作详见 `WEB_APP_README.md`。

### 快速开始（命令行）

```bash
# 基于 PDB
python main.py --pdb sample_protein.pdb --output results/ --plot

# 基于 FASTA
python main.py --fasta sample_protein.fasta --output results/ --plot

# 指定工具与输出格式
python main.py --pdb protein.pdb --tool psicov --format excel --verbose
```

完整参数、输出说明与架构请见 `README.md`。

### 真实数据流程

`REAL_DATA_README.md` 给出“真实生物学原理 + 实验数据驱动”的实现细节。

快速验证：

```bash
# Windows
test_real_data.bat

# macOS / Linux
chmod +x test_real_data.sh
./test_real_data.sh

# 或直接运行
python test_real_data.py
```

脚本会生成真实数据示例、运行分析并产出可视化与报告，便于一键核对流程。

### 常见问题

- 启动失败/端口占用：确认 Python 版本、依赖安装与 5000 端口是否空闲
- 文件上传失败：检查格式与大小（≤50MB）
- 可视化异常：更新 matplotlib 后端或确认数据格式
- 外部工具不可用：流程将降级为内置方法，可用 `utils.print_dependency_report()` 自检

更多问题参见 `WEB_APP_README.md` 与 `README.md` 的故障排除章节。

### 文档导航（精选）

- `README.md`：完整功能与参数说明
- `REAL_DATA_README.md`：真实数据与算法说明
- `WEB_APP_README.md`：Web 前后端使用说明
- `requirements.txt`：依赖清单


