# -*- coding: utf-8 -*-
"""
Reviewer版：1 μs、3个独立replica的接触存活概率分析

主要修改
--------
1. 保留原Figure 3.2B的接触存活概率热图逻辑。
2. 修复原代码“保存ts但没有切换到对应坐标”的快照Bug。
3. 不再限制为200个快照；默认分析完整1 μs轨迹。
4. 每个replica单独计算接触存活概率矩阵和稳定接触数。
5. 计算三个replica的平均矩阵、SD矩阵以及稳定接触数mean ± SD。
6. 自动输出审稿人需要的replica-level CSV和散点+误差条图。
7. 保留温度差异图、接触概率累积分布、Top变化接触等原有分析。

依赖
----
pip install MDAnalysis numpy pandas matplotlib seaborn

重要说明
--------
MDAnalysis中的trajectory时间通常是ps。本代码按照ts.time进行采样，
因此snapshot_interval_ns=0.5表示每0.5 ns取一帧。
"""

import os
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# 1. 基本设置
# ============================================================

sns.set_theme(style="white")

# 蛋白名称：运行BsBgl1A时改成 "BsBgl1A"
protein_name = "9UPT"

# 输出目录
output_dir = Path(r"D:/GH1/trj/9upt/9U_reviewer")
output_dir.mkdir(parents=True, exist_ok=True)

# β链范围
beta_ranges = {
    'β1': (11, 15),
    'β2': (75, 79),
    'β3': (113, 118),
    'β4': (160, 162),
    'β5': (216, 222),
    'β6': (291, 294),
    'β7': (351, 353),
    'β8': (398, 401)
}

# α螺旋范围
alpha_ranges = {
     'α1': (57, 71),
    'α2': (95, 111),
    'α3': (137, 157),
    'α4': (187, 211),
    'α5': (233, 255),
    'α6': (332, 345),
    'α7': (373, 392),
    'α8': (434, 445)
}

# 温度-轨迹映射：请修改成自己的实际路径
temp_data = {
    300: {
        "topology": r"D:/GH1/trj/9upt/300/protein.pdb",
        "trajectories": [
            r"D:/GH1/trj/9upt/300/fit1.xtc",
            r"D:/GH1/trj/9upt/300/fit2.xtc",
            r"D:/GH1/trj/9upt/300/fit3.xtc",
        ],
    },
    325: {
        "topology": r"D:/GH1/trj/9upt/325/protein.pdb",
        "trajectories": [
            r"D:/GH1/trj/9upt/325/fit1.xtc",
            r"D:/GH1/trj/9upt/325/fit2.xtc",
            r"D:/GH1/trj/9upt/325/fit3.xtc",
        ],
    },
    350: {
        "topology": r"D:/GH1/trj/9upt/350/protein.pdb",
        "trajectories": [
            r"D:/GH1/trj/9upt/350/fit1.xtc",
            r"D:/GH1/trj/9upt/350/fit2.xtc",
            r"D:/GH1/trj/9upt/350/fit3.xtc",
        ],
    },
}

# 接触阈值，单位Å
distance_threshold = 8.0

# 每隔多少ns取一帧
snapshot_interval_ns = 0.5

# 分析时间窗口
# 完整1 μs：0.0到None
# 若只分析平衡后的200–1000 ns：改成200.0和1000.0
analysis_start_ns = 0.0
analysis_end_ns = None

# 存活概率≥0.5定义为稳定接触
survival_threshold = 0.5

contact_detection_threshold = 0.5
significant_decrease = 0.3
top_n_contacts = 10

# 是否排除序列上相邻接触
# 0：完全保持原分析；3：排除|i-j|≤3的局部接触
min_sequence_separation = 0


# ============================================================
# 2. 残基范围与文件检查
# ============================================================

def get_beta_residues_slice():
    """
    保持原代码定义：
    从第一个β链起点到最后一个β链终点的连续残基区间。
    注意：该区间也包含中间的α螺旋和loop。
    """
    beta_starts = [value[0] for value in beta_ranges.values()]
    beta_ends = [value[1] for value in beta_ranges.values()]

    min_beta = min(beta_starts) - 1
    max_beta = max(beta_ends) - 1

    print(f"分析残基范围（0起始索引）: {min_beta} 至 {max_beta}")
    return slice(min_beta, max_beta + 1)


def validate_input_files():
    missing_files = []

    for temp, data in temp_data.items():
        if not Path(data["topology"]).exists():
            missing_files.append(data["topology"])

        for trajectory in data["trajectories"]:
            if not Path(trajectory).exists():
                missing_files.append(trajectory)

    if missing_files:
        print("\n以下文件不存在，请修改temp_data中的路径：")
        for path in missing_files:
            print(f"  {path}")
        raise FileNotFoundError("输入文件路径错误。")


# ============================================================
# 3. 轨迹采样与接触计算
# ============================================================

def iter_sampled_frames(
    universe,
    interval_ns,
    start_ns=0.0,
    end_ns=None,
):
    """
    根据轨迹实际时间取帧。

    MDAnalysis的ts.time通常是ps：
    0.5 ns = 500 ps。
    """
    interval_ps = interval_ns * 1000.0
    start_ps = start_ns * 1000.0
    end_ps = None if end_ns is None else end_ns * 1000.0

    next_sample_ps = start_ps
    tolerance = max(interval_ps * 1e-6, 1e-6)

    for ts in universe.trajectory:
        current_time_ps = float(ts.time)

        if current_time_ps + tolerance < start_ps:
            continue

        if end_ps is not None and current_time_ps - tolerance > end_ps:
            break

        if current_time_ps + tolerance >= next_sample_ps:
            yield ts
            next_sample_ps += interval_ps


def calculate_contact_matrix(ca_coords, threshold):
    """
    计算单帧接触矩阵，只保留上三角i<j。
    """
    displacement = (
        ca_coords[:, np.newaxis, :]
        - ca_coords[np.newaxis, :, :]
    )
    distance_matrix = np.sqrt(
        np.sum(displacement * displacement, axis=2)
    )

    contacts = distance_matrix < threshold
    contacts = np.triu(contacts, k=1)

    if min_sequence_separation > 0:
        row_idx, col_idx = np.indices(contacts.shape)
        contacts &= (
            col_idx - row_idx
        ) > min_sequence_separation

    return contacts


def make_upper_mask(matrix_shape):
    mask = np.triu(
        np.ones(matrix_shape, dtype=bool),
        k=1,
    )

    if min_sequence_separation > 0:
        row_idx, col_idx = np.indices(matrix_shape)
        mask &= (
            col_idx - row_idx
        ) > min_sequence_separation

    return mask


def analyze_single_replica(
    temp,
    replica_index,
    topology,
    traj_path,
    beta_residues,
):
    """
    每个replica单独分析。

    返回：
    raw_survival_prob：未进行0.5过滤的完整概率矩阵
    filtered_survival_prob：仅保留概率≥0.5的矩阵，用于原Figure B
    stable_contact_count：概率≥0.5的稳定接触数
    """
    print(
        f"\n  开始分析 {temp}K replica {replica_index}: "
        f"{traj_path}"
    )

    universe = mda.Universe(topology, traj_path)

    beta_selection = (
        f"name CA and resid "
        f"{beta_residues.start + 1}:{beta_residues.stop}"
    )
    beta_ca = universe.select_atoms(beta_selection)

    n_residues = len(beta_ca)
    if n_residues == 0:
        raise ValueError(
            f"没有选中CA原子，请检查PDB残基编号：{beta_selection}"
        )

    contact_counts = np.zeros(
        (n_residues, n_residues),
        dtype=np.uint32,
    )

    sampled_times_ns = []

    # 关键修复：
    # 直接在轨迹循环当前帧读取beta_ca.positions，
    # 不再先保存ts后错误地重复读取同一帧坐标。
    for ts in iter_sampled_frames(
        universe,
        snapshot_interval_ns,
        analysis_start_ns,
        analysis_end_ns,
    ):
        ca_coords = beta_ca.positions.copy()
        frame_contacts = calculate_contact_matrix(
            ca_coords,
            distance_threshold,
        )

        contact_counts += frame_contacts.astype(np.uint32)
        sampled_times_ns.append(float(ts.time) / 1000.0)

    n_snapshots = len(sampled_times_ns)

    if n_snapshots == 0:
        raise RuntimeError(
            f"{traj_path}没有取到任何快照，请检查时间范围。"
        )

    upper_raw_prob = (
        contact_counts.astype(float)
        / float(n_snapshots)
    )

    # 对称化，用于热图
    raw_survival_prob = (
        upper_raw_prob + upper_raw_prob.T
    )

    filtered_survival_prob = np.where(
        raw_survival_prob >= survival_threshold,
        raw_survival_prob,
        0.0,
    )

    upper_mask = make_upper_mask(
        upper_raw_prob.shape
    )

    stable_contact_count = int(
        np.sum(
            (upper_raw_prob >= survival_threshold)
            & upper_mask
        )
    )

    detected_values = upper_raw_prob[
        upper_mask & (upper_raw_prob > 0)
    ]

    mean_detected_probability = (
        float(np.mean(detected_values))
        if detected_values.size > 0
        else np.nan
    )

    print(f"    选中CA数: {n_residues}")
    print(f"    快照数: {n_snapshots}")
    print(
        f"    时间范围: "
        f"{sampled_times_ns[0]:.3f}–"
        f"{sampled_times_ns[-1]:.3f} ns"
    )
    print(
        f"    稳定接触数(P≥{survival_threshold}): "
        f"{stable_contact_count}"
    )

    return {
        "temperature": temp,
        "replica": replica_index,
        "trajectory": traj_path,
        "n_residues": n_residues,
        "n_snapshots": n_snapshots,
        "start_time_ns": sampled_times_ns[0],
        "end_time_ns": sampled_times_ns[-1],
        "stable_contact_count": stable_contact_count,
        "mean_detected_probability": mean_detected_probability,
        "raw_survival_prob": raw_survival_prob,
        "filtered_survival_prob": filtered_survival_prob,
    }


def analyze_temperature(temp, data, beta_residues):
    """
    分析某一温度下的3个独立replica。

    返回：
    - replica_results
    - mean_raw_prob
    - sd_raw_prob
    - mean_filtered_prob
    """
    topology = data["topology"]
    trajectories = data["trajectories"]

    replica_results = []

    for replica_index, traj_path in enumerate(
        trajectories,
        start=1,
    ):
        result = analyze_single_replica(
            temp=temp,
            replica_index=replica_index,
            topology=topology,
            traj_path=traj_path,
            beta_residues=beta_residues,
        )
        replica_results.append(result)

        np.save(
            output_dir
            / (
                f"{protein_name}_{temp}K_rep{replica_index}_"
                "raw_survival_prob.npy"
            ),
            result["raw_survival_prob"],
        )

        np.save(
            output_dir
            / (
                f"{protein_name}_{temp}K_rep{replica_index}_"
                "filtered_survival_prob.npy"
            ),
            result["filtered_survival_prob"],
        )

    raw_stack = np.stack(
        [
            item["raw_survival_prob"]
            for item in replica_results
        ],
        axis=0,
    )

    # 三个replica逐接触对取平均和SD
    mean_raw_prob = np.mean(raw_stack, axis=0)
    sd_raw_prob = np.std(raw_stack, axis=0, ddof=1)

    # Figure B：
    # 先对3个replica概率取平均，然后应用P≥0.5阈值。
    mean_filtered_prob = np.where(
        mean_raw_prob >= survival_threshold,
        mean_raw_prob,
        0.0,
    )

    np.save(
        output_dir
        / f"{protein_name}_{temp}K_mean_raw_survival_prob.npy",
        mean_raw_prob,
    )

    np.save(
        output_dir
        / f"{protein_name}_{temp}K_SD_survival_prob.npy",
        sd_raw_prob,
    )

    np.save(
        output_dir
        / f"{protein_name}_{temp}K_mean_filtered_survival_prob.npy",
        mean_filtered_prob,
    )

    return (
        replica_results,
        mean_raw_prob,
        sd_raw_prob,
        mean_filtered_prob,
    )


# ============================================================
# 4. 热图坐标和绘图
# ============================================================

def build_module_ticks(
    matrix_shape,
    beta_residues,
):
    beta_order = list(beta_ranges.items())
    beta_centers = []

    for label, (start, end) in beta_order:
        beta_start_0 = (
            start - 1 - beta_residues.start
        )
        beta_end_0 = (
            end - 1 - beta_residues.start
        )
        beta_centers.append(
            (beta_start_0 + beta_end_0) / 2
        )

    alpha_order = list(alpha_ranges.items())
    alpha_centers = []

    for label, (start, end) in alpha_order:
        alpha_start_0 = (
            start - 1 - beta_residues.start
        )
        alpha_end_0 = (
            end - 1 - beta_residues.start
        )

        if (
            alpha_start_0 < matrix_shape[0]
            and alpha_end_0 > 0
        ):
            alpha_centers.append(
                (alpha_start_0 + alpha_end_0) / 2
            )
        else:
            alpha_centers.append(None)

    all_centers = []
    all_labels = []

    for center, (label, _) in zip(
        beta_centers,
        beta_order,
    ):
        if 0 <= center < matrix_shape[0]:
            all_centers.append(center)
            all_labels.append(label)

    for center, (label, _) in zip(
        alpha_centers,
        alpha_order,
    ):
        if (
            center is not None
            and 0 <= center < matrix_shape[0]
        ):
            all_centers.append(center)
            all_labels.append(label)

    sorted_pairs = sorted(
        zip(all_centers, all_labels),
        key=lambda item: item[0],
    )

    sorted_centers = [
        item[0] for item in sorted_pairs
    ]
    sorted_labels = [
        item[1] for item in sorted_pairs
    ]

    return sorted_centers, sorted_labels


def plot_contact_map(
    survival_prob,
    temp,
    total_contacts,
    beta_residues,
    output_path,
    subtitle="Mean of 3 independent replicas",
):
    """
    保留原Figure 3.2B样式。
    LQBG8使用Reds；BsBgl1A可以改成Blues。
    """
    plt.figure(figsize=(14, 12))
    ax = plt.gca()

    centers, labels = build_module_ticks(
        survival_prob.shape,
        beta_residues,
    )

    cmap_name = (
        "Purples"
        if protein_name.upper() == "9UPT"
        else "Blues"
    )

    sns.heatmap(
        survival_prob,
        cmap=cmap_name,
        vmin=0,
        vmax=1.0,
        square=True,
        cbar_kws={
            "shrink": 0.8,
            "label": (
                "Survival probabilities of contacts"
            ),
        },
        ax=ax,
    )

    ax.set_xticks(centers)
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel("Structural module")
    ax.set_ylabel("Structural module")

    ax.set_title(
        f"{protein_name} ({temp} K)\n"
        f"Stable contacts (P≥{survival_threshold}): "
        f"{total_contacts}; {subtitle}",
        loc="left",
    )

    ax.tick_params(
        axis="both",
        which="major",
        length=6,
        width=1.5,
        direction="out",
        bottom=True,
        left=True,
    )

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close()

    print(f"  接触图已保存: {output_path}")


def plot_sd_map(
    sd_prob,
    temp,
    beta_residues,
    output_path,
):
    """
    各接触概率在3个replica间的SD热图，可放Supplementary。
    """
    plt.figure(figsize=(14, 12))
    ax = plt.gca()

    centers, labels = build_module_ticks(
        sd_prob.shape,
        beta_residues,
    )

    vmax = max(float(np.max(sd_prob)), 1e-8)

    sns.heatmap(
        sd_prob,
        cmap="Greys",
        vmin=0,
        vmax=vmax,
        square=True,
        cbar_kws={
            "shrink": 0.8,
            "label": (
                "SD of contact survival probability"
            ),
        },
        ax=ax,
    )

    ax.set_xticks(centers)
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel("Structural module")
    ax.set_ylabel("Structural module")
    ax.set_title(
        f"{protein_name} ({temp} K): "
        "replicate-level SD",
        loc="left",
    )

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close()

    print(f"  SD图已保存: {output_path}")


def plot_probability_difference(
    prob_t1,
    prob_t2,
    temp1,
    temp2,
    beta_residues,
    output_path,
):
    plt.figure(figsize=(14, 12))
    ax = plt.gca()

    diff = prob_t2 - prob_t1

    centers, labels = build_module_ticks(
        diff.shape,
        beta_residues,
    )

    colors = [
        (0.8, 0.8, 0.8),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 1.0),
    ]

    cmap = LinearSegmentedColormap.from_list(
        "Blues_diff",
        colors,
        N=256,
    )

    vmax = max(
        abs(float(np.min(diff))),
        abs(float(np.max(diff))),
        1e-8,
    )

    sns.heatmap(
        diff,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        square=True,
        cbar_kws={
            "shrink": 0.8,
            "label": (
                f"Probability difference "
                f"({temp2} K - {temp1} K)"
            ),
        },
        ax=ax,
    )

    ax.set_xticks(centers)
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel("Structural module")
    ax.set_ylabel("Structural module")
    ax.set_title(
        f"{protein_name}: contact probability difference "
        f"({temp1} K → {temp2} K)",
        loc="left",
    )

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close()

    print(
        f"  概率差异热图已保存: {output_path}"
    )


# ============================================================
# 5. 温度间接触变化分析
# ============================================================

def count_lost_contacts(
    prob_t1,
    prob_t2,
):
    mask = make_upper_mask(prob_t1.shape)

    t1_contacts = (
        prob_t1 >= survival_threshold
    ) & mask

    t2_contacts = (
        prob_t2 >= survival_threshold
    ) & mask

    lost_mask = t1_contacts & (~t2_contacts)

    lost = int(np.sum(lost_mask))
    total_t1 = int(np.sum(t1_contacts))
    total_t2 = int(np.sum(t2_contacts))

    return lost, total_t1, total_t2


def get_structural_label(global_resid):
    for label, (start, end) in beta_ranges.items():
        if start <= global_resid <= end:
            return label

    for label, (start, end) in alpha_ranges.items():
        if start <= global_resid <= end:
            return label

    return "non-secondary"


def find_top_n_changing_contacts(
    prob_t1,
    prob_t2,
    beta_residues,
    n=10,
):
    diff = prob_t2 - prob_t1
    mask = make_upper_mask(diff.shape)

    significant_decreases = np.where(
        (prob_t1 > contact_detection_threshold)
        & (diff < -significant_decrease)
        & mask
    )

    changes = diff[significant_decreases]

    if len(changes) == 0:
        return []

    indices = np.argsort(changes)[:n]

    results = []

    for idx in indices:
        i = int(significant_decreases[0][idx])
        j = int(significant_decreases[1][idx])

        global_i = (
            i + beta_residues.start + 1
        )
        global_j = (
            j + beta_residues.start + 1
        )

        results.append({
            "residue_i": global_i,
            "residue_j": global_j,
            "region_i": get_structural_label(global_i),
            "region_j": get_structural_label(global_j),
            "prob_t1": float(prob_t1[i, j]),
            "prob_t2": float(prob_t2[i, j]),
            "change": float(diff[i, j]),
        })

    return results


def plot_probability_distribution_all_temperatures(
    all_mean_raw_probs,
    output_path,
):
    """
    将300、325、350 K的接触概率累积分布画到同一张图。
    """
    plt.figure(figsize=(10, 6))

    for temp in sorted(all_mean_raw_probs):
        matrix = all_mean_raw_probs[temp]
        mask = make_upper_mask(matrix.shape)

        values = matrix[mask]
        values = values[values > 0]

        if values.size == 0:
            continue

        sorted_values = np.sort(values)
        cumulative = (
            np.arange(1, len(sorted_values) + 1)
            / len(sorted_values)
        )

        plt.plot(
            sorted_values,
            cumulative,
            linewidth=2,
            label=f"{temp} K",
        )

    plt.axvline(
        x=survival_threshold,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Stable-contact threshold "
            f"({survival_threshold})"
        ),
    )

    plt.xlabel("Contact survival probability")
    plt.ylabel("Cumulative distribution")
    plt.title(
        f"{protein_name}: contact-survival "
        "probability distribution"
    )
    plt.legend(frameon=False)
    plt.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )
    plt.close()

    print(
        f"  累积分布图已保存: {output_path}"
    )


# ============================================================
# 6. Reviewer需要的replica-level图和CSV
# ============================================================

def plot_stable_contact_statistics(
    replica_dataframe,
    output_path,
):
    """
    每个温度显示3个replica散点；
    中心点和误差条表示mean ± SD。
    """
    temperatures = sorted(
        replica_dataframe["temperature"].unique()
    )

    fig, ax = plt.subplots(figsize=(7, 5.5))

    for x_index, temp in enumerate(temperatures):
        values = (
            replica_dataframe.loc[
                replica_dataframe["temperature"] == temp,
                "stable_contact_count",
            ]
            .astype(float)
            .to_numpy()
        )

        offsets = np.linspace(
            -0.08,
            0.08,
            len(values),
        )

        ax.scatter(
            np.full(len(values), x_index)
            + offsets,
            values,
            s=55,
            zorder=3,
            label=None,
        )

        mean_value = float(np.mean(values))
        sd_value = (
            float(np.std(values, ddof=1))
            if len(values) > 1
            else 0.0
        )

        ax.errorbar(
            x_index,
            mean_value,
            yerr=sd_value,
            fmt="o",
            markersize=7,
            capsize=6,
            linewidth=1.6,
            zorder=4,
        )

    ax.set_xticks(
        range(len(temperatures))
    )
    ax.set_xticklabels(
        [f"{temp} K" for temp in temperatures]
    )

    ax.set_xlabel("Temperature")
    ax.set_ylabel(
        "Stable contact count\n"
        f"(survival probability ≥ "
        f"{survival_threshold})"
    )
    ax.set_title(
        f"{protein_name}: stable contacts "
        "(n = 3 replicas)"
    )
    ax.tick_params(direction="out")

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=600,
    )
    plt.close(fig)

    print(
        f"  稳定接触统计图已保存: {output_path}"
    )


def make_summary_dataframe(
    replica_dataframe,
):
    summary = (
        replica_dataframe
        .groupby(
            "temperature",
            as_index=False,
        )
        .agg(
            n_replicas=(
                "replica",
                "count",
            ),
            stable_contacts_mean=(
                "stable_contact_count",
                "mean",
            ),
            stable_contacts_sd=(
                "stable_contact_count",
                "std",
            ),
            stable_contacts_min=(
                "stable_contact_count",
                "min",
            ),
            stable_contacts_max=(
                "stable_contact_count",
                "max",
            ),
            mean_detected_probability_mean=(
                "mean_detected_probability",
                "mean",
            ),
            mean_detected_probability_sd=(
                "mean_detected_probability",
                "std",
            ),
        )
    )

    summary.insert(
        0,
        "protein",
        protein_name,
    )

    return summary


# ============================================================
# 7. 主程序
# ============================================================

if __name__ == "__main__":
    print(
        "=== Reviewer版接触存活概率分析开始 ==="
    )
    print(f"蛋白: {protein_name}")
    print(
        f"采样间隔: {snapshot_interval_ns} ns"
    )
    print(
        f"分析时间: {analysis_start_ns} ns 至 "
        f"{analysis_end_ns if analysis_end_ns is not None else '轨迹末尾'}"
    )

    validate_input_files()

    beta_residues = get_beta_residues_slice()

    all_replica_results = []
    all_mean_raw_probs = {}
    all_mean_filtered_probs = {}
    all_sd_probs = {}
    all_total_contacts_from_mean_map = {}

    # --------------------------------------------------------
    # A. 每个温度分别分析3个replica
    # --------------------------------------------------------
    for temp, data in sorted(temp_data.items()):
        print(f"\n========== {temp} K ==========")

        (
            replica_results,
            mean_raw_prob,
            sd_raw_prob,
            mean_filtered_prob,
        ) = analyze_temperature(
            temp,
            data,
            beta_residues,
        )

        all_replica_results.extend(
            replica_results
        )
        all_mean_raw_probs[temp] = (
            mean_raw_prob
        )
        all_mean_filtered_probs[temp] = (
            mean_filtered_prob
        )
        all_sd_probs[temp] = sd_raw_prob

        mask = make_upper_mask(
            mean_filtered_prob.shape
        )

        total_contacts_mean_map = int(
            np.sum(
                (
                    mean_filtered_prob
                    >= survival_threshold
                )
                & mask
            )
        )

        all_total_contacts_from_mean_map[
            temp
        ] = total_contacts_mean_map

        # 原Figure 3.2B：3个replica平均概率矩阵
        plot_contact_map(
            survival_prob=mean_filtered_prob,
            temp=temp,
            total_contacts=total_contacts_mean_map,
            beta_residues=beta_residues,
            output_path=(
                output_dir
                / (
                    f"{protein_name}_"
                    f"beta_contact_map_{temp}K_"
                    "mean3rep.png"
                )
            ),
        )

        # Supplementary：replica间SD矩阵
        plot_sd_map(
            sd_prob=sd_raw_prob,
            temp=temp,
            beta_residues=beta_residues,
            output_path=(
                output_dir
                / (
                    f"{protein_name}_"
                    f"beta_contact_map_{temp}K_"
                    "SD3rep.png"
                )
            ),
        )

        # 每个replica单独热图，可用于检查重复一致性
        for result in replica_results:
            plot_contact_map(
                survival_prob=(
                    result[
                        "filtered_survival_prob"
                    ]
                ),
                temp=temp,
                total_contacts=(
                    result[
                        "stable_contact_count"
                    ]
                ),
                beta_residues=beta_residues,
                output_path=(
                    output_dir
                    / (
                        f"{protein_name}_"
                        f"{temp}K_rep"
                        f"{result['replica']}_"
                        "contact_map.png"
                    )
                ),
                subtitle=(
                    f"Replica {result['replica']}"
                ),
            )

    # --------------------------------------------------------
    # B. 导出replica-level统计表
    # --------------------------------------------------------
    replica_rows = []

    for result in all_replica_results:
        replica_rows.append({
            "protein": protein_name,
            "temperature": result[
                "temperature"
            ],
            "replica": result["replica"],
            "trajectory": result[
                "trajectory"
            ],
            "n_residues": result[
                "n_residues"
            ],
            "n_snapshots": result[
                "n_snapshots"
            ],
            "start_time_ns": result[
                "start_time_ns"
            ],
            "end_time_ns": result[
                "end_time_ns"
            ],
            "stable_contact_count": result[
                "stable_contact_count"
            ],
            "mean_detected_probability": (
                result[
                    "mean_detected_probability"
                ]
            ),
        })

    replica_dataframe = pd.DataFrame(
        replica_rows
    )

    replica_csv = (
        output_dir
        / (
            f"{protein_name}_"
            "contact_statistics_by_replica.csv"
        )
    )

    replica_dataframe.to_csv(
        replica_csv,
        index=False,
    )

    summary_dataframe = (
        make_summary_dataframe(
            replica_dataframe
        )
    )

    summary_csv = (
        output_dir
        / (
            f"{protein_name}_"
            "contact_statistics_mean_SD.csv"
        )
    )

    summary_dataframe.to_csv(
        summary_csv,
        index=False,
    )

    print(
        f"\nreplica统计已保存: {replica_csv}"
    )
    print(
        f"mean±SD统计已保存: {summary_csv}"
    )

    print(
        "\n=== Replica-level稳定接触数 ==="
    )
    print(
        replica_dataframe[
            [
                "temperature",
                "replica",
                "stable_contact_count",
                "n_snapshots",
                "start_time_ns",
                "end_time_ns",
            ]
        ].to_string(index=False)
    )

    print(
        "\n=== 各温度mean ± SD ==="
    )
    print(
        summary_dataframe.to_string(
            index=False
        )
    )

    # 审稿人最需要的图
    plot_stable_contact_statistics(
        replica_dataframe=replica_dataframe,
        output_path=(
            output_dir
            / (
                f"{protein_name}_"
                "stable_contacts_"
                "replicates_mean_SD.png"
            )
        ),
    )

    # --------------------------------------------------------
    # C. 温度差异与消失接触分析
    # --------------------------------------------------------
    temperatures = sorted(
        temp_data.keys()
    )
    temp_pairs = list(
        zip(
            temperatures[:-1],
            temperatures[1:],
        )
    )

    lost_rows = []

    for temp1, temp2 in temp_pairs:
        prob_t1 = all_mean_raw_probs[
            temp1
        ]
        prob_t2 = all_mean_raw_probs[
            temp2
        ]

        lost, total_t1, total_t2 = (
            count_lost_contacts(
                prob_t1,
                prob_t2,
            )
        )

        percent_lost = (
            lost / total_t1 * 100.0
            if total_t1 > 0
            else np.nan
        )

        print(
            f"\n温度从{temp1}K升至{temp2}K："
        )
        print(
            f"  平均矩阵稳定接触数: "
            f"{total_t1} → {total_t2}"
        )
        print(f"  消失接触数: {lost}")
        print(
            f"  消失比例: "
            f"{percent_lost:.2f}%"
        )

        lost_rows.append({
            "protein": protein_name,
            "temperature_from": temp1,
            "temperature_to": temp2,
            "stable_contacts_from": total_t1,
            "stable_contacts_to": total_t2,
            "lost_contacts": lost,
            "lost_percentage": percent_lost,
        })

        plot_probability_difference(
            prob_t1=prob_t1,
            prob_t2=prob_t2,
            temp1=temp1,
            temp2=temp2,
            beta_residues=beta_residues,
            output_path=(
                output_dir
                / (
                    f"{protein_name}_"
                    f"prob_diff_{temp1}K_"
                    f"{temp2}K.png"
                )
            ),
        )

        top_contacts = (
            find_top_n_changing_contacts(
                prob_t1=prob_t1,
                prob_t2=prob_t2,
                beta_residues=beta_residues,
                n=top_n_contacts,
            )
        )

        top_dataframe = pd.DataFrame(
            top_contacts
        )

        top_dataframe.to_csv(
            output_dir
            / (
                f"{protein_name}_"
                f"top_contact_decreases_"
                f"{temp1}K_{temp2}K.csv"
            ),
            index=False,
        )

    pd.DataFrame(lost_rows).to_csv(
        output_dir
        / (
            f"{protein_name}_"
            "lost_contact_summary.csv"
        ),
        index=False,
    )

    # --------------------------------------------------------
    # D. 接触概率累积分布
    # --------------------------------------------------------
    plot_probability_distribution_all_temperatures(
        all_mean_raw_probs=(
            all_mean_raw_probs
        ),
        output_path=(
            output_dir
            / (
                f"{protein_name}_"
                "contact_probability_"
                "cumulative_distribution.png"
            )
        ),
    )

    print(
        "\n=== 全部分析完成 ==="
    )
    print(f"结果目录: {output_dir}")
    print(
        "\n最重要的审稿回复文件："
    )
    print(
        f"1. {protein_name}_"
        "contact_statistics_by_replica.csv"
    )
    print(
        f"2. {protein_name}_"
        "contact_statistics_mean_SD.csv"
    )
    print(
        f"3. {protein_name}_"
        "stable_contacts_"
        "replicates_mean_SD.png"
    )
    print(
        f"4. {protein_name}_"
        "beta_contact_map_300K_mean3rep.png 等"
    )
