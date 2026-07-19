from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. 路径和参数
# ============================================================

LOG_DIR = Path(r"D:\GH1\nri\9upt\9upt 300\logs")
OUT_DIR = LOG_DIR / "train_test_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_RESIDUES = 447
TOP_FRACTION = 0.01  # 比较概率最高的前1%边

TRAIN_FILE = LOG_DIR / "out_probs_train.npy"
TEST_FILE = LOG_DIR / "out_probs_test.npy"


# BsBgl1A βα模块范围
# 这里采用1-based残基编号，闭区间
MODULES = {
      "βα1": (11, 71),     # 1-11
    "βα2": (75, 111),       # 12-34
    "βα3": (113, 157),      # 35-47
    "βα4": (160, 211),       # 48-70
    "βα5": (216, 255),      # 71-90
    "βα6": (291, 345),      # 91-109 (包含下方的 DRY 基序)
    "βα7": (351, 392),    # 110-126
    "βα8": (398, 445)     # 127-152
}


# ============================================================
# 2. 基础函数
# ============================================================

def load_mean_interaction_probability(path: Path) -> np.ndarray:
    """
    读取形状为：
      (samples, directed_edges, edge_types)

    将第0类视为no-edge，定义相互作用概率：
      p_interaction = 1 - p_no_edge

    最后对所有样本取平均。
    """
    probs = np.load(path, mmap_mode="r")

    print(f"Loading {path.name}")
    print("  shape:", probs.shape)
    print("  dtype:", probs.dtype)

    if probs.ndim != 3:
        raise ValueError(
            f"{path.name}应为三维数组 "
            f"(samples, edges, edge_types)，实际为{probs.shape}"
        )

    expected_edges = NUM_RESIDUES * (NUM_RESIDUES - 1)

    if probs.shape[1] != expected_edges:
        raise ValueError(
            f"边数不匹配：期望{expected_edges}，"
            f"实际{probs.shape[1]}"
        )

    if probs.shape[2] < 2:
        raise ValueError("edge_types数量异常。")

    # 分批求和，避免一次性占用过多内存
    running_sum = np.zeros(probs.shape[1], dtype=np.float64)

    for i in range(probs.shape[0]):
        # 0号类型为 no-edge
        running_sum += 1.0 - probs[i, :, 0].astype(np.float64)

    mean_prob = running_sum / probs.shape[0]
    return mean_prob


def vector_to_directed_matrix(
    edge_vector: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    """
    根据原NRI的off_diag顺序恢复有向矩阵。

    原代码使用：
      np.where(off_diag)[0] 作为sender
      np.where(off_diag)[1] 作为receiver
    """
    off_diag = np.ones((num_nodes, num_nodes), dtype=bool)
    np.fill_diagonal(off_diag, False)

    senders, receivers = np.where(off_diag)

    matrix = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    matrix[senders, receivers] = edge_vector

    return matrix


def top_edge_indices(
    values: np.ndarray,
    fraction: float,
) -> set:
    n_top = max(1, int(values.size * fraction))
    indices = np.argpartition(values, -n_top)[-n_top:]
    return set(indices.tolist())


def jaccard_index(set_a: set, set_b: set) -> float:
    union = set_a | set_b
    if not union:
        return np.nan
    return len(set_a & set_b) / len(union)


def node_strength(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    outgoing: 从该节点出发的边概率总和
    incoming: 指向该节点的边概率总和
    total: 二者之和
    """
    outgoing = matrix.sum(axis=1)
    incoming = matrix.sum(axis=0)
    total = outgoing + incoming
    return outgoing, incoming, total


def module_strength(
    matrix: np.ndarray,
    modules: dict,
) -> pd.DataFrame:
    rows = []

    for module, (start, end) in modules.items():
        # 从1-based闭区间转换为Python索引
        indices = np.arange(start - 1, end)

        outgoing = matrix[indices, :].sum()
        incoming = matrix[:, indices].sum()
        total = outgoing + incoming

        # 按模块残基数标准化，避免大模块天然更高
        n_residues = len(indices)

        rows.append({
            "module": module,
            "start": start,
            "end": end,
            "n_residues": n_residues,
            "outgoing_strength": outgoing / n_residues,
            "incoming_strength": incoming / n_residues,
            "total_strength": total / n_residues,
        })

    return pd.DataFrame(rows)


# ============================================================
# 3. 读取并平均边概率
# ============================================================

train_vector = load_mean_interaction_probability(TRAIN_FILE)
test_vector = load_mean_interaction_probability(TEST_FILE)

print("\nMean interaction probability:")
print("  train:", train_vector.mean())
print("  test :", test_vector.mean())


# ============================================================
# 4. 边概率相关性
# ============================================================

pearson_r, pearson_p = pearsonr(train_vector, test_vector)
spearman_r, spearman_p = spearmanr(train_vector, test_vector)

train_top = top_edge_indices(train_vector, TOP_FRACTION)
test_top = top_edge_indices(test_vector, TOP_FRACTION)

jaccard = jaccard_index(train_top, test_top)
overlap_fraction = len(train_top & test_top) / len(train_top)


# ============================================================
# 5. 恢复残基矩阵并比较节点连接强度
# ============================================================

train_matrix = vector_to_directed_matrix(
    train_vector,
    NUM_RESIDUES,
)

test_matrix = vector_to_directed_matrix(
    test_vector,
    NUM_RESIDUES,
)

train_out, train_in, train_total = node_strength(train_matrix)
test_out, test_in, test_total = node_strength(test_matrix)

degree_pearson_r, degree_pearson_p = pearsonr(
    train_total,
    test_total,
)

degree_spearman_r, degree_spearman_p = spearmanr(
    train_total,
    test_total,
)


# ============================================================
# 6. 保存残基级节点结果
# ============================================================

residue_df = pd.DataFrame({
    "residue_index": np.arange(1, NUM_RESIDUES + 1),
    "train_outgoing_strength": train_out,
    "test_outgoing_strength": test_out,
    "train_incoming_strength": train_in,
    "test_incoming_strength": test_in,
    "train_total_strength": train_total,
    "test_total_strength": test_total,
})

residue_df["train_total_rank"] = residue_df[
    "train_total_strength"
].rank(ascending=False, method="min")

residue_df["test_total_rank"] = residue_df[
    "test_total_strength"
].rank(ascending=False, method="min")

residue_df.to_csv(
    OUT_DIR / "residue_node_strength_train_test.csv",
    index=False,
)


# ============================================================
# 7. 模块级比较
# ============================================================

train_module = module_strength(train_matrix, MODULES)
test_module = module_strength(test_matrix, MODULES)

module_df = train_module.merge(
    test_module,
    on=["module", "start", "end", "n_residues"],
    suffixes=("_train", "_test"),
)

module_df["train_rank"] = module_df[
    "total_strength_train"
].rank(ascending=False, method="min")

module_df["test_rank"] = module_df[
    "total_strength_test"
].rank(ascending=False, method="min")

module_rank_r, module_rank_p = spearmanr(
    module_df["total_strength_train"],
    module_df["total_strength_test"],
)

module_df.to_csv(
    OUT_DIR / "module_strength_train_test.csv",
    index=False,
)


# ============================================================
# 8. 保存统计结果
# ============================================================

summary = {
    "train_samples": int(np.load(TRAIN_FILE, mmap_mode="r").shape[0]),
    "test_samples": int(np.load(TEST_FILE, mmap_mode="r").shape[0]),
    "number_of_directed_edges": int(train_vector.size),
    "edge_probability_pearson_r": float(pearson_r),
    "edge_probability_pearson_p": float(pearson_p),
    "edge_probability_spearman_r": float(spearman_r),
    "edge_probability_spearman_p": float(spearman_p),
    "top_edge_fraction": float(TOP_FRACTION),
    "top_edge_jaccard": float(jaccard),
    "top_edge_overlap_fraction": float(overlap_fraction),
    "node_strength_pearson_r": float(degree_pearson_r),
    "node_strength_pearson_p": float(degree_pearson_p),
    "node_strength_spearman_r": float(degree_spearman_r),
    "node_strength_spearman_p": float(degree_spearman_p),
    "module_strength_spearman_r": float(module_rank_r),
    "module_strength_spearman_p": float(module_rank_p),
}

with open(
    OUT_DIR / "train_test_validation_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

pd.DataFrame([summary]).to_csv(
    OUT_DIR / "train_test_validation_summary.csv",
    index=False,
)


# ============================================================
# 9. 绘图：边概率散点图
# 为避免绘制近20万个点过慢，随机抽样20000条边
# ============================================================

rng = np.random.default_rng(42)
plot_n = min(20000, train_vector.size)
plot_indices = rng.choice(
    train_vector.size,
    size=plot_n,
    replace=False,
)

plt.figure(figsize=(7, 6))
plt.scatter(
    train_vector[plot_indices],
    test_vector[plot_indices],
    s=8,
    alpha=0.25,
)

min_value = min(
    train_vector[plot_indices].min(),
    test_vector[plot_indices].min(),
)

max_value = max(
    train_vector[plot_indices].max(),
    test_vector[plot_indices].max(),
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    linewidth=1,
)

plt.xlabel("Mean interaction probability in training split")
plt.ylabel("Mean interaction probability in held-out test split")
plt.title(
    "NRI edge-probability agreement\n"
    f"Pearson r = {pearson_r:.3f}; "
    f"Spearman ρ = {spearman_r:.3f}"
)

plt.tight_layout()
plt.savefig(
    OUT_DIR / "train_test_edge_probability_scatter.png",
    dpi=600,
)

plt.savefig(
    OUT_DIR / "train_test_edge_probability_scatter.pdf",
)

plt.close()


# ============================================================
# 10. 绘图：模块连接强度比较
# ============================================================

x = np.arange(len(module_df))
width = 0.36

plt.figure(figsize=(9, 5.5))

plt.bar(
    x - width / 2,
    module_df["total_strength_train"],
    width,
    label="Training split",
)

plt.bar(
    x + width / 2,
    module_df["total_strength_test"],
    width,
    label="Held-out test split",
)

plt.xticks(x, module_df["module"])
plt.xlabel("TIM-barrel module")
plt.ylabel("Normalized total interaction strength")
plt.title(
    "Module-level NRI network agreement\n"
    f"Spearman ρ = {module_rank_r:.3f}"
)
plt.legend(frameon=False)

plt.tight_layout()
plt.savefig(
    OUT_DIR / "train_test_module_strength.png",
    dpi=600,
)

plt.savefig(
    OUT_DIR / "train_test_module_strength.pdf",
)

plt.close()


# ============================================================
# 11. 输出终端结果
# ============================================================

print("\n==========================================")
print("Train–test NRI network validation")
print("==========================================")
print(f"Edge Pearson r       = {pearson_r:.6f}")
print(f"Edge Spearman rho    = {spearman_r:.6f}")
print(f"Top-edge Jaccard     = {jaccard:.6f}")
print(f"Top-edge overlap     = {overlap_fraction:.6f}")
print(f"Node Pearson r       = {degree_pearson_r:.6f}")
print(f"Node Spearman rho    = {degree_spearman_r:.6f}")
print(f"Module Spearman rho  = {module_rank_r:.6f}")

print("\nModule ranking:")
print(
    module_df[
        [
            "module",
            "total_strength_train",
            "total_strength_test",
            "train_rank",
            "test_rank",
        ]
    ].sort_values("test_rank")
)

print("\nResults saved to:")
print(OUT_DIR)