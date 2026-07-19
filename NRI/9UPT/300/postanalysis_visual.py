import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

parser = argparse.ArgumentParser('Visualize the distribution of learned edges between residues.')
parser.add_argument('--num-residues', type=int, required=True,
                    help='Number of residues of the PDB (e.g., GPCR sequence length).')
parser.add_argument('--threshold', type=float, default=0.1,
                    help='threshold for plotting edges.')
parser.add_argument('--filename', type=str, default='logs/out_probs_train.npy',
                    help='File name of the probs file.')
args = parser.parse_args()

# ==========================================
# GPCR 拓扑结构域定义 (用户需根据实际序列调整)
# ==========================================
# 格式: "结构域名称": (起始索引, 结束索引) -> [起始, 结束)
# 请根据你具体研究的 GPCR 序列（如 UniProt 标注）修改以下残基区间
GPCR_DOMAINS = {
    "βα1": (11, 71),     # 1-11
    "βα2": (75, 111),       # 12-34
    "βα3": (113, 157),      # 35-47
    "βα4": (160, 211),       # 48-70
    "βα5": (216, 255),      # 71-90
    "βα6": (291, 345),      # 91-109 (包含下方的 DRY 基序)
    "βα7": (351, 392),    # 110-126
    "βα8": (398, 445)     # 127-152
}

def getEdgeResults(threshold=False):
    # a.shape: [num_samples, num_edges, num_edge_types]
    a = np.load(args.filename)
    
    # 网络输出了 4 种边类型，去除第一种（表示无连接），保留其余相互作用边
    probs = a[:, :, 1] + a[:, :, 2] + a[:, :, 3]

    # 直接沿样本维度求平均，计算边在整个时序或批次中出现的平均概率
    results = np.mean(probs, axis=0)

    if threshold:
        # 过滤掉低于阈值的噪声连接
        results[results < args.threshold] = 0

    # 还原成 NxN 的邻接矩阵格式
    edges_results = np.zeros((args.num_residues, args.num_residues))
    count = 0
    for i in range(args.num_residues):
        for j in range(args.num_residues):
            if i != j:
                edges_results[i, j] = results[count]
                count += 1
            else:
                # 对角线（自身作用）置 0
                edges_results[i, j] = 0

    return edges_results


def get_domain_level_interactions(edges_results, domains):
    """
    基于用户定义的结构域字典，计算不同 Domain 之间的平均互作强度矩阵
    """
    domain_names = list(domains.keys())
    num_domains = len(domain_names)
    domain_matrix = np.zeros((num_domains, num_domains))
    
    for i, name_i in enumerate(domain_names):
        start_i, end_i = domains[name_i]
        len_i = end_i - start_i
        
        # 防止因超参数错误导致的除以0
        if len_i <= 0: continue 
        
        for j, name_j in enumerate(domain_names):
            start_j, end_j = domains[name_j]
            len_j = end_j - start_j
            
            if len_j <= 0: continue
            
            if i == j:
                # 域内残基互作设为 0（关注跨域相互作用）
                domain_matrix[i, j] = 0
            else:
                # 提取两个结构域对应的子矩阵，求总互作并平均化
                sub_matrix = edges_results[start_i:end_i, start_j:end_j]
                domain_matrix[i, j] = np.sum(sub_matrix) / (len_i * len_j)
                
    return domain_matrix, domain_names


if __name__ == "__main__":
    os.makedirs('logs', exist_ok=True)

    # ---------------------------------------------------------
    # Step 1: 绘制残基级别的全局互作热图 (Residue-Level)
    # ---------------------------------------------------------
    print("Generating residue-level heatmap...")
    edges_results_visual = getEdgeResults(threshold=True)
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(edges_results_visual, linewidth=0, cmap="Blues", vmax=1.0, vmin=0.0)
    plt.title("Residue-Level Interaction Map")
    plt.xlabel("Residue Index")
    plt.ylabel("Residue Index")
    plt.savefig('logs/probs.png', dpi=600, bbox_inches='tight')
    plt.close()

    # ---------------------------------------------------------
    # Step 2: 绘制基于 GPCR 拓扑的结构域互作热图 (Domain-Level)
    # ---------------------------------------------------------
    print("Generating GPCR domain-level heatmap...")
    # 获取原始边权重（不过滤，以确保结构域平均的准确性）
    edges_results_raw = getEdgeResults(threshold=False)
    
    # 映射到 TM 和 Loop 结构域
    domain_matrix, domain_names = get_domain_level_interactions(edges_results_raw, GPCR_DOMAINS)

    # 对域级别的平均互作矩阵进行转置和阈值过滤
    domain_matrix_T = domain_matrix.T
    domain_matrix_T[domain_matrix_T < args.threshold] = 0

    plt.figure(figsize=(12, 10))
    # 为清晰起见，打上具体的 Domain 标签
    ax = sns.heatmap(domain_matrix_T, linewidth=1, cmap="Blues", vmax=1.0, vmin=0.0,
                     xticklabels=domain_names, yticklabels=domain_names)
    plt.title("Domain-Level Interactions")
    # 反转 y 轴，使得对角线排布符合阅读习惯
    # ax.invert_yaxis() 
    plt.savefig('logs/edges_domain.png', dpi=600, bbox_inches='tight')
    plt.close()

    print("Visualization complete! Heatmaps saved to logs/probs.png and logs/edges_domain.png")

    
