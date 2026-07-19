import MDAnalysis as mda
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import os

def calculate_q_from_xtc(native_pdb, trajectory_xtc, cutoff=8.0):
    """从 xtc 轨迹计算每帧的 Q 值"""
    u = mda.Universe(native_pdb, trajectory_xtc)
    native_ca = u.select_atoms("name CA")
    q_values = []

    native_contacts = set()
    n = len(native_ca)
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(native_ca[i].position - native_ca[j].position)
            if dist < cutoff:
                native_contacts.add((i, j))

    if not native_contacts:
        raise ValueError("未找到天然接触对")

    for ts in u.trajectory:
        target_ca = u.select_atoms("name CA")
        if len(native_ca) != len(target_ca):
            raise ValueError("CA 原子数量不一致")

        target_contacts = 0
        for i, j in native_contacts:
            dist = np.linalg.norm(target_ca[i].position - target_ca[j].position)
            if dist < cutoff:
                target_contacts += 1

        q = target_contacts / len(native_contacts)
        q_values.append(q)
    return q_values

def read_rmsd_from_xvg(xvg_file):
    """从 Gromacs 的 xvg 文件中读取 RMSD 数据，并将单位从 nm 转为 Å"""
    rmsd_values = []
    with open(xvg_file, 'r') as f:
        for line in f:
            if line.startswith(('@', '#')):
                continue  # 跳过注释行
            parts = line.strip().split()
            if len(parts) >= 2:
                rmsd_nm = float(parts[1])
                rmsd_A = rmsd_nm * 10.0  # nm -> Å
                rmsd_values.append(rmsd_A)
    return rmsd_values

# ---------------- 主程序 ----------------

# 文件路径
native_pdb_path = "D:/GH1/trj/9upt/350/protein.pdb"
trajectory_paths = [
    "D:/GH1/trj/9upt/350/fit1.xtc",
    "D:/GH1/trj/9upt/350/fit2.xtc",
    "D:/GH1/trj/9upt/350/fit3.xtc"
]
rmsd_xvg_paths = [
    "D:/GH1/trj/9upt/350/rmsd1.xvg",
    "D:/GH1/trj/9upt/350/rmsd2.xvg",
    "D:/GH1/trj/9upt/350/rmsd3.xvg"
]

output_folder = "D:/GH1/trj/9upt/350Q-rmsd"
os.makedirs(output_folder, exist_ok=True)

# 初始化
all_rmsd = []
all_q = []

for traj_path, rmsd_path in zip(trajectory_paths, rmsd_xvg_paths):
    if not os.path.exists(traj_path):
        print(f"错误：XTC 文件 {traj_path} 未找到。")
        continue
    if not os.path.exists(rmsd_path):
        print(f"错误：RMSD 文件 {rmsd_path} 未找到。")
        continue

    try:
        q_vals = calculate_q_from_xtc(native_pdb_path, traj_path)
        rmsd_vals = read_rmsd_from_xvg(rmsd_path)

        # 保证 rmsd 和 q 数量一样
        min_len = min(len(q_vals), len(rmsd_vals))
        q_vals = q_vals[:min_len]
        rmsd_vals = rmsd_vals[:min_len]

        all_q.extend(q_vals)
        all_rmsd.extend(rmsd_vals)

        print(f"处理完成：{traj_path} 和 {rmsd_path}，帧数={min_len}")

    except Exception as e:
        print(f"处理文件 {traj_path} 或 {rmsd_path} 时出错：{e}")

# 绘图
if all_rmsd and all_q:
    all_rmsd = np.array(all_rmsd)
    all_q = np.array(all_q)

    print(f"总帧数：{len(all_rmsd)}")
    print(f"RMSD 范围: {all_rmsd.min():.2f} ~ {all_rmsd.max():.2f} Å")
    print(f"Q 范围: {all_q.min():.2f} ~ {all_q.max():.2f}")

    # 固定 RMSD 横坐标范围为 0~5 Å
    bins_rmsd = np.linspace(0, 5, 100)
    bins_q = np.linspace(all_q.min(), all_q.max(), 100)

    counts, xedges, yedges = np.histogram2d(all_rmsd, all_q, bins=[bins_rmsd, bins_q])

    counts = np.where(counts == 0, np.nan, counts)
    log_counts = np.log(counts)

    X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2,
                       (yedges[:-1] + yedges[1:]) / 2)

    plt.figure(figsize=(8, 6))
    cmap = cm.Purples

    contour = plt.contourf(X, Y, log_counts.T, levels=20, cmap=cmap)

    cbar = plt.colorbar(contour)
    cbar.set_label('ln(count)', fontsize=12)

    plt.xlabel('RMSD (Å)', fontsize=14)
    plt.ylabel('Q', fontsize=14)
    plt.title('RMSD vs Q Distribution', fontsize=16)
    plt.xlim(0, 5)  # 限制横坐标范围
    plt.tight_layout()

    save_path = os.path.join(output_folder, "rmsd_vs_3009u.png")
    plt.savefig(save_path, dpi=600)
    print(f"图保存到：{save_path}")

    plt.close()

else:
    print("没有有效数据用于绘图。")
