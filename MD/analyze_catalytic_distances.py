from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


# ============================================================
# 1. 路径设置
# ============================================================

ROOT = Path(r"D:\GH1\trj")

PROTEINS = {
    "bsm": "BsBgl1A",
    "9upt": "9UPT",
    "lqm": "LQBG8",
}

TEMPERATURES = [300, 325, 350]
REPLICATES = [1, 2, 3]

# 你的文件名格式：
# catalytic_distance1.xvg
# catalytic_distance2.xvg
# catalytic_distance3.xvg
FILE_TEMPLATE = "catalytic_distance{replicate}.xvg"

# 去除前100 ns
# 若不想去除前100 ns，改成 0
EQUILIBRATION_NS = 100.0

# block平均窗口
BLOCK_SIZE_NS = 50.0

OUTPUT_DIR = ROOT / "catalytic_distance_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 读取GROMACS XVG文件
# ============================================================

def read_xvg(filepath: Path) -> pd.DataFrame:
    rows = []

    with filepath.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            # 跳过GROMACS注释和标题
            if line.startswith(("#", "@", "&")):
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            try:
                time_ps = float(parts[0])
                distance_nm = float(parts[1])
            except ValueError:
                continue

            rows.append((time_ps, distance_nm))

    if not rows:
        raise ValueError(f"没有在文件中读取到数值数据：{filepath}")

    df = pd.DataFrame(
        rows,
        columns=["time_ps", "distance_nm"],
    )

    # ps转ns
    df["time_ns"] = df["time_ps"] / 1000.0

    # nm转Å
    df["distance_A"] = df["distance_nm"] * 10.0

    return df


# ============================================================
# 3. 计算95%置信区间
# ============================================================

def mean_ci95(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n == 0:
        return np.nan, np.nan, np.nan

    mean_value = np.mean(values)

    if n == 1:
        return mean_value, np.nan, np.nan

    sem = stats.sem(values)
    margin = stats.t.ppf(0.975, df=n - 1) * sem

    return (
        mean_value,
        mean_value - margin,
        mean_value + margin,
    )


# ============================================================
# 4. 自动读取所有文件
# ============================================================

def load_all_data():
    all_data = []

    for protein_folder, protein_name in PROTEINS.items():
        for temperature in TEMPERATURES:
            for replicate in REPLICATES:

                filename = FILE_TEMPLATE.format(
                    replicate=replicate
                )

                filepath = (
                    ROOT
                    / protein_folder
                    / str(temperature)
                    / filename
                )

                if not filepath.exists():
                    print(f"未找到文件：{filepath}")
                    continue

                try:
                    df = read_xvg(filepath)
                except Exception as exc:
                    print(f"读取失败：{filepath}")
                    print(exc)
                    continue

                df["protein"] = protein_name
                df["protein_folder"] = protein_folder
                df["temperature_K"] = temperature
                df["replicate"] = replicate

                all_data.append(df)

                print(f"成功读取：{filepath}")

    if not all_data:
        raise RuntimeError(
            "没有找到任何XVG文件，请检查ROOT路径和文件名。"
        )

    result = pd.concat(all_data, ignore_index=True)

    # 删除前100 ns
    result = result[
        result["time_ns"] >= EQUILIBRATION_NS
    ].copy()

    return result


# ============================================================
# 5. 每个独立重复的统计
# ============================================================

def calculate_replica_summary(data):
    summary = (
        data.groupby(
            [
                "protein",
                "protein_folder",
                "temperature_K",
                "replicate",
            ],
            as_index=False,
        )
        .agg(
            mean_distance_A=("distance_A", "mean"),
            median_distance_A=("distance_A", "median"),
            sd_distance_A=("distance_A", "std"),
            min_distance_A=("distance_A", "min"),
            max_distance_A=("distance_A", "max"),
            q25_distance_A=(
                "distance_A",
                lambda x: x.quantile(0.25),
            ),
            q75_distance_A=(
                "distance_A",
                lambda x: x.quantile(0.75),
            ),
            n_frames=("distance_A", "size"),
        )
    )

    summary["CV_percent"] = (
        summary["sd_distance_A"]
        / summary["mean_distance_A"]
        * 100
    )

    return summary


# ============================================================
# 6. 三个重复合并后的条件统计
# ============================================================

def calculate_condition_summary(replica_summary):
    rows = []

    for keys, group in replica_summary.groupby(
        ["protein", "protein_folder", "temperature_K"]
    ):
        protein, protein_folder, temperature = keys

        replicate_means = group[
            "mean_distance_A"
        ].to_numpy()

        mean_value, ci_low, ci_high = mean_ci95(
            replicate_means
        )

        rows.append(
            {
                "protein": protein,
                "protein_folder": protein_folder,
                "temperature_K": temperature,
                "n_replicates": len(group),
                "mean_distance_A": mean_value,
                "CI95_low_A": ci_low,
                "CI95_high_A": ci_high,
                "between_replica_SD_A": (
                    np.std(replicate_means, ddof=1)
                    if len(replicate_means) > 1
                    else np.nan
                ),
                "mean_CV_percent": group[
                    "CV_percent"
                ].mean(),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 7. Block平均
# ============================================================

def calculate_block_summary(data):
    df = data.copy()

    df["block"] = np.floor(
        (
            df["time_ns"]
            - EQUILIBRATION_NS
        )
        / BLOCK_SIZE_NS
    ).astype(int)

    summary = (
        df.groupby(
            [
                "protein",
                "protein_folder",
                "temperature_K",
                "replicate",
                "block",
            ],
            as_index=False,
        )
        .agg(
            block_start_ns=("time_ns", "min"),
            block_end_ns=("time_ns", "max"),
            mean_distance_A=("distance_A", "mean"),
            sd_distance_A=("distance_A", "std"),
            n_frames=("distance_A", "size"),
        )
    )

    return summary


# ============================================================
# 8. 与300 K相比的变化
# ============================================================

def calculate_change_from_300K(condition_summary):
    reference = (
        condition_summary[
            condition_summary["temperature_K"] == 300
        ][["protein", "mean_distance_A"]]
        .rename(
            columns={
                "mean_distance_A":
                "mean_distance_300K_A"
            }
        )
    )

    result = condition_summary.merge(
        reference,
        on="protein",
        how="left",
    )

    result["delta_from_300K_A"] = (
        result["mean_distance_A"]
        - result["mean_distance_300K_A"]
    )

    result["percent_change_from_300K"] = (
        result["delta_from_300K_A"]
        / result["mean_distance_300K_A"]
        * 100
    )

    return result


# ============================================================
# 9. 绘制时间序列
# ============================================================

def plot_time_series(data):
    for protein in data["protein"].unique():

        subset = data[
            data["protein"] == protein
        ].copy()

        fig, ax = plt.subplots(figsize=(8, 5))

        for temperature in TEMPERATURES:
            for replicate in REPLICATES:

                rep_data = subset[
                    (
                        subset["temperature_K"]
                        == temperature
                    )
                    &
                    (
                        subset["replicate"]
                        == replicate
                    )
                ].sort_values("time_ns")

                if rep_data.empty:
                    continue

                rolling = (
                    rep_data["distance_A"]
                    .rolling(
                        window=500,
                        center=True,
                        min_periods=1,
                    )
                    .mean()
                )

                ax.plot(
                    rep_data["time_ns"],
                    rolling,
                    linewidth=1.0,
                    alpha=0.8,
                    label=(
                        f"{temperature} K, "
                        f"Rep {replicate}"
                    ),
                )

        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(
            "Catalytic-residue distance (Å)"
        )
        ax.set_title(
            f"{protein}: catalytic-residue distance"
        )

        ax.legend(
            frameon=False,
            fontsize=8,
            ncol=2,
        )

        fig.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"{protein}_distance_timeseries.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ============================================================
# 10. 绘制温度变化图
# ============================================================

def plot_temperature_summary(
    replica_summary,
    condition_summary,
):
    for protein in condition_summary[
        "protein"
    ].unique():

        condition_data = condition_summary[
            condition_summary["protein"] == protein
        ].sort_values("temperature_K")

        replica_data = replica_summary[
            replica_summary["protein"] == protein
        ]

        fig, ax = plt.subplots(figsize=(6, 5))

        x = condition_data[
            "temperature_K"
        ].to_numpy()

        y = condition_data[
            "mean_distance_A"
        ].to_numpy()

        lower_error = (
            y
            - condition_data[
                "CI95_low_A"
            ].to_numpy()
        )

        upper_error = (
            condition_data[
                "CI95_high_A"
            ].to_numpy()
            - y
        )

        ax.errorbar(
            x,
            y,
            yerr=np.vstack(
                [lower_error, upper_error]
            ),
            marker="o",
            linewidth=1.5,
            capsize=5,
            label="Mean ± 95% CI",
        )

        # 画出三个独立重复
        for temperature in TEMPERATURES:

            values = replica_data[
                replica_data["temperature_K"]
                == temperature
            ]["mean_distance_A"].to_numpy()

            if len(values) == 0:
                continue

            jitter = np.linspace(
                -2,
                2,
                len(values),
            )

            ax.scatter(
                np.full(
                    len(values),
                    temperature,
                )
                + jitter,
                values,
                s=40,
                zorder=3,
            )

        ax.set_xticks(TEMPERATURES)
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel(
            "Mean catalytic-residue distance (Å)"
        )
        ax.set_title(protein)

        ax.legend(frameon=False)

        fig.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"{protein}_temperature_summary.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ============================================================
# 11. 主程序
# ============================================================

def main():
    print("开始读取XVG文件……")

    data = load_all_data()

    replica_summary = calculate_replica_summary(
        data
    )

    condition_summary = calculate_condition_summary(
        replica_summary
    )

    block_summary = calculate_block_summary(data)

    final_summary = calculate_change_from_300K(
        condition_summary
    )

    data.to_csv(
        OUTPUT_DIR
        / "all_catalytic_distance_data.csv",
        index=False,
    )

    replica_summary.to_csv(
        OUTPUT_DIR
        / "replica_summary.csv",
        index=False,
    )

    block_summary.to_csv(
        OUTPUT_DIR
        / "block_summary.csv",
        index=False,
    )

    final_summary.to_csv(
        OUTPUT_DIR
        / "condition_summary.csv",
        index=False,
    )

    plot_time_series(data)

    plot_temperature_summary(
        replica_summary,
        condition_summary,
    )

    print("\n分析完成。")
    print(f"结果保存在：{OUTPUT_DIR}")

    print("\n条件统计结果：")
    print(
        final_summary[
            [
                "protein",
                "temperature_K",
                "n_replicates",
                "mean_distance_A",
                "CI95_low_A",
                "CI95_high_A",
                "mean_CV_percent",
                "delta_from_300K_A",
                "percent_change_from_300K",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()