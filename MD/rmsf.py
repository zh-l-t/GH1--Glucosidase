from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


# ============================================================
# 1. 路径和基本参数
# ============================================================

ROOT = Path(r"D:/GH1/trj")

OUTPUT_DIR = ROOT / "RMSF_1us_quantitative_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 三种蛋白信息
# folder_name必须与D:/GH1/trj/下的文件夹名称一致
PROTEIN_INFO = {
    "bsm": {
        "display_name": "BsBgl1A",
        "optimal_temperature_C": 45
    },
    "9upt": {
        "display_name": "9UPT",
        "optimal_temperature_C": 65
    },
    "lqm": {
        "display_name": "LQBG8",
        "optimal_temperature_C": 70
    }
}


# 模拟温度
SIMULATION_TEMPERATURES = [300, 325, 350]

# 三次独立重复
REPLICATES = [1, 2, 3]

# 每次模拟时长
TRAJECTORY_LENGTH_US = 1.0

# GROMACS RMSF通常以nm输出
# 转换为Å：1 nm = 10 Å
NM_TO_ANGSTROM = 10.0

# 高柔性残基阈值
# 2.0 Å = 0.20 nm
FLEXIBLE_THRESHOLD_A = 2.0

# 是否去除蛋白两端残基
# 0：不去除
# 5：去掉N端5个和C端5个残基
TRIM_TERMINAL_RESIDUES = 0

# 图像分辨率
FIGURE_DPI = 600

# 蛋白显示顺序
PROTEIN_ORDER = [
    PROTEIN_INFO["bsm"]["display_name"],
    PROTEIN_INFO["9upt"]["display_name"],
    PROTEIN_INFO["lqm"]["display_name"]
]

# 模拟温度对应颜色
TEMPERATURE_COLORS = {
    300: "#377eb8",
    325: "#ff7f00",
    350: "#4daf4a"
}


# ============================================================
# 2. 读取GROMACS XVG文件
# ============================================================

def read_rmsf_xvg(file_path):
    """
    读取GROMACS RMSF XVG文件。

    默认：
    第一列：残基编号
    第二列：RMSF，单位为nm

    返回：
    Residue
    RMSF_nm
    RMSF_A
    """

    rows = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:
            line = line.strip()

            if not line:
                continue

            # 忽略XVG注释和绘图信息
            if line.startswith("#") or line.startswith("@"):
                continue

            values = line.split()

            if len(values) < 2:
                continue

            try:
                residue = float(values[0])
                rmsf_nm = float(values[1])
                rows.append([residue, rmsf_nm])
            except ValueError:
                continue

    if not rows:
        raise ValueError(
            f"文件中没有读取到有效RMSF数据：\n{file_path}"
        )

    df = pd.DataFrame(
        rows,
        columns=["Residue", "RMSF_nm"]
    )

    df["Residue"] = df["Residue"].round().astype(int)

    # 去除无效数据
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Residue", "RMSF_nm"])
    df = df[df["RMSF_nm"] >= 0].copy()

    # 转换为Å
    df["RMSF_A"] = df["RMSF_nm"] * NM_TO_ANGSTROM

    if df.empty:
        raise ValueError(
            f"清除无效值后没有可用数据：\n{file_path}"
        )

    return df


# ============================================================
# 3. 可选：去除末端残基
# ============================================================

def trim_terminal_residues(df, trim_number=0):
    """
    去除N端和C端指定数量的残基。

    trim_number=0：
        不去除。

    trim_number=5：
        N端和C端各去除5个残基。
    """

    if trim_number <= 0:
        return df.copy()

    if len(df) <= 2 * trim_number:
        warnings.warn(
            f"当前只有{len(df)}个残基，无法从两端各去除"
            f"{trim_number}个残基，因此保留全部残基。"
        )
        return df.copy()

    return df.iloc[
        trim_number:-trim_number
    ].copy()


# ============================================================
# 4. 批量读取全部RMSF数据
# ============================================================

replicate_summary_rows = []
all_residue_data = []

missing_files = []
failed_files = []


for protein_folder, protein_meta in PROTEIN_INFO.items():

    protein_name = protein_meta["display_name"]
    optimal_temperature_C = (
        protein_meta["optimal_temperature_C"]
    )

    for temperature_K in SIMULATION_TEMPERATURES:

        for replicate in REPLICATES:

            file_path = (
                ROOT
                / protein_folder
                / str(temperature_K)
                / f"rmsf{replicate}.xvg"
            )

            if not file_path.exists():
                missing_files.append(str(file_path))
                print(f"[缺少文件] {file_path}")
                continue

            try:
                raw_df = read_rmsf_xvg(file_path)

            except Exception as error:
                failed_files.append(
                    {
                        "File": str(file_path),
                        "Error": str(error)
                    }
                )

                print(f"[读取失败] {file_path}")
                print(error)
                continue

            analysis_df = trim_terminal_residues(
                raw_df,
                TRIM_TERMINAL_RESIDUES
            )

            # 保存逐残基数据
            raw_df["Protein"] = protein_name
            raw_df["Protein_folder"] = protein_folder
            raw_df["Optimal_temperature_C"] = (
                optimal_temperature_C
            )
            raw_df["Simulation_temperature_K"] = temperature_K
            raw_df["Replicate"] = replicate
            raw_df["Trajectory_length_us"] = TRAJECTORY_LENGTH_US

            all_residue_data.append(raw_df)

            # 最大RMSF及其残基位置
            max_index = analysis_df["RMSF_A"].idxmax()

            maximum_rmsf_A = analysis_df.loc[
                max_index,
                "RMSF_A"
            ]

            maximum_rmsf_residue = analysis_df.loc[
                max_index,
                "Residue"
            ]

            # 高柔性残基
            flexible_mask = (
                analysis_df["RMSF_A"]
                > FLEXIBLE_THRESHOLD_A
            )

            flexible_residue_number = int(
                flexible_mask.sum()
            )

            flexible_residue_percent = (
                flexible_residue_number
                / len(analysis_df)
                * 100
            )

            replicate_summary_rows.append(
                {
                    "Protein": protein_name,
                    "Protein_folder": protein_folder,
                    "Optimal_temperature_C": (
                        optimal_temperature_C
                    ),
                    "Simulation_temperature_K": temperature_K,
                    "Replicate": replicate,
                    "Trajectory_length_us": TRAJECTORY_LENGTH_US,
                    "File_name": file_path.name,
                    "Total_residues_raw": len(raw_df),
                    "Residues_used_for_analysis": len(
                        analysis_df
                    ),
                    "Mean_RMSF_A": (
                        analysis_df["RMSF_A"].mean()
                    ),
                    "Median_RMSF_A": (
                        analysis_df["RMSF_A"].median()
                    ),
                    "SD_among_residues_A": (
                        analysis_df["RMSF_A"].std(ddof=1)
                    ),
                    "Minimum_RMSF_A": (
                        analysis_df["RMSF_A"].min()
                    ),
                    "Maximum_RMSF_A": maximum_rmsf_A,
                    "Maximum_RMSF_residue": (
                        maximum_rmsf_residue
                    ),
                    "Flexible_threshold_A": (
                        FLEXIBLE_THRESHOLD_A
                    ),
                    "Flexible_residue_number": (
                        flexible_residue_number
                    ),
                    "Flexible_residue_percent": (
                        flexible_residue_percent
                    )
                }
            )


# ============================================================
# 5. 检查数据读取情况
# ============================================================

if not replicate_summary_rows:
    raise RuntimeError(
        "没有读取到任何RMSF文件。\n\n"
        "请检查文件结构，例如：\n"
        "D:/GH1/trj/bsm/300/rmsf1.xvg\n"
        "D:/GH1/trj/bsm/300/rmsf2.xvg\n"
        "D:/GH1/trj/bsm/300/rmsf3.xvg\n"
        "D:/GH1/trj/9upt/300/rmsf1.xvg\n"
        "D:/GH1/trj/lqm/300/rmsf1.xvg"
    )


replicate_summary_df = pd.DataFrame(
    replicate_summary_rows
)

residue_df = pd.concat(
    all_residue_data,
    ignore_index=True
)


# 设置蛋白顺序
replicate_summary_df["Protein"] = pd.Categorical(
    replicate_summary_df["Protein"],
    categories=PROTEIN_ORDER,
    ordered=True
)

residue_df["Protein"] = pd.Categorical(
    residue_df["Protein"],
    categories=PROTEIN_ORDER,
    ordered=True
)


replicate_summary_df = replicate_summary_df.sort_values(
    [
        "Protein",
        "Simulation_temperature_K",
        "Replicate"
    ]
)

residue_df = residue_df.sort_values(
    [
        "Protein",
        "Simulation_temperature_K",
        "Replicate",
        "Residue"
    ]
)


# ============================================================
# 6. 导出每个独立重复的结果
# ============================================================

replicate_summary_df.to_csv(
    OUTPUT_DIR / "01_RMSF_replicate_statistics_1us.csv",
    index=False,
    encoding="utf-8-sig"
)

residue_df.to_csv(
    OUTPUT_DIR / "02_All_residue_RMSF_data_1us.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. 计算每组均值、SD和SEM
# ============================================================

group_summary_df = (
    replicate_summary_df
    .groupby(
        [
            "Protein",
            "Optimal_temperature_C",
            "Simulation_temperature_K"
        ],
        observed=True,
        as_index=False
    )
    .agg(
        Mean_RMSF_A=(
            "Mean_RMSF_A",
            "mean"
        ),
        SD_between_replicates_A=(
            "Mean_RMSF_A",
            "std"
        ),
        SEM_between_replicates_A=(
            "Mean_RMSF_A",
            lambda x: (
                x.std(ddof=1) / np.sqrt(x.count())
                if x.count() > 1
                else np.nan
            )
        ),
        Mean_median_RMSF_A=(
            "Median_RMSF_A",
            "mean"
        ),
        Mean_maximum_RMSF_A=(
            "Maximum_RMSF_A",
            "mean"
        ),
        SD_maximum_RMSF_A=(
            "Maximum_RMSF_A",
            "std"
        ),
        Mean_flexible_residue_percent=(
            "Flexible_residue_percent",
            "mean"
        ),
        SD_flexible_residue_percent=(
            "Flexible_residue_percent",
            "std"
        ),
        N_replicates=(
            "Replicate",
            "count"
        )
    )
)


group_summary_df["Mean_RMSF_mean_SD_A"] = (
    group_summary_df["Mean_RMSF_A"].map(
        lambda value: f"{value:.3f}"
    )
    + " ± "
    + group_summary_df["SD_between_replicates_A"].map(
        lambda value: (
            f"{value:.3f}"
            if pd.notna(value)
            else "NA"
        )
    )
)


group_summary_df["Flexible_percent_mean_SD"] = (
    group_summary_df[
        "Mean_flexible_residue_percent"
    ].map(
        lambda value: f"{value:.2f}"
    )
    + " ± "
    + group_summary_df[
        "SD_flexible_residue_percent"
    ].map(
        lambda value: (
            f"{value:.2f}"
            if pd.notna(value)
            else "NA"
        )
    )
)


group_summary_df.to_csv(
    OUTPUT_DIR / "03_RMSF_group_summary_1us.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\n========== RMSF定量汇总：单位Å ==========\n")

print(
    group_summary_df[
        [
            "Protein",
            "Optimal_temperature_C",
            "Simulation_temperature_K",
            "Mean_RMSF_mean_SD_A",
            "Flexible_percent_mean_SD",
            "N_replicates"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. 双因素ANOVA
# ============================================================

anova_df = replicate_summary_df.copy()

anova_df["Protein"] = (
    anova_df["Protein"].astype(str)
)

anova_df["Simulation_temperature_K"] = (
    anova_df["Simulation_temperature_K"].astype(str)
)


anova_model = ols(
    (
        "Mean_RMSF_A ~ "
        "C(Protein) * C(Simulation_temperature_K)"
    ),
    data=anova_df
).fit()


anova_table = sm.stats.anova_lm(
    anova_model,
    typ=2
)


anova_table.to_csv(
    OUTPUT_DIR / "04_Two_way_ANOVA_mean_RMSF_1us.csv",
    encoding="utf-8-sig"
)


print("\n========== 双因素ANOVA ==========\n")
print(anova_table)


# ============================================================
# 9. Tukey检验：每种蛋白内部比较三个温度
# ============================================================

temperature_tukey_results = []


for protein_name in PROTEIN_ORDER:

    sub_df = replicate_summary_df[
        replicate_summary_df["Protein"].astype(str)
        == protein_name
    ].copy()

    if sub_df["Simulation_temperature_K"].nunique() < 2:
        continue

    tukey_result = pairwise_tukeyhsd(
        endog=sub_df["Mean_RMSF_A"],
        groups=(
            sub_df["Simulation_temperature_K"]
            .astype(str)
        ),
        alpha=0.05
    )

    tukey_df = pd.DataFrame(
        tukey_result._results_table.data[1:],
        columns=tukey_result._results_table.data[0]
    )

    tukey_df.insert(
        0,
        "Protein",
        protein_name
    )

    temperature_tukey_results.append(tukey_df)


if temperature_tukey_results:

    temperature_tukey_df = pd.concat(
        temperature_tukey_results,
        ignore_index=True
    )

    # 确保p-adj为数值
    temperature_tukey_df["p-adj"] = pd.to_numeric(
        temperature_tukey_df["p-adj"],
        errors="coerce"
    )

    temperature_tukey_df.to_csv(
        OUTPUT_DIR
        / "05_Tukey_temperature_within_protein_1us.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "\n========== 各蛋白内部温度Tukey比较 ==========\n"
    )
    print(temperature_tukey_df.to_string(index=False))

else:
    temperature_tukey_df = pd.DataFrame()


# ============================================================
# 10. Tukey检验：同一温度比较三种蛋白
# ============================================================

protein_tukey_results = []


for temperature_K in SIMULATION_TEMPERATURES:

    sub_df = replicate_summary_df[
        replicate_summary_df[
            "Simulation_temperature_K"
        ] == temperature_K
    ].copy()

    if sub_df["Protein"].nunique() < 2:
        continue

    tukey_result = pairwise_tukeyhsd(
        endog=sub_df["Mean_RMSF_A"],
        groups=sub_df["Protein"].astype(str),
        alpha=0.05
    )

    tukey_df = pd.DataFrame(
        tukey_result._results_table.data[1:],
        columns=tukey_result._results_table.data[0]
    )

    tukey_df.insert(
        0,
        "Simulation_temperature_K",
        temperature_K
    )

    protein_tukey_results.append(tukey_df)


if protein_tukey_results:

    protein_tukey_df = pd.concat(
        protein_tukey_results,
        ignore_index=True
    )

    protein_tukey_df["p-adj"] = pd.to_numeric(
        protein_tukey_df["p-adj"],
        errors="coerce"
    )

    protein_tukey_df.to_csv(
        OUTPUT_DIR
        / "06_Tukey_proteins_at_each_temperature_1us.csv",
        index=False,
        encoding="utf-8-sig"
    )

else:
    protein_tukey_df = pd.DataFrame()


# ============================================================
# 11. 显著性标记函数
# ============================================================

def p_to_star(p_value):
    """
    将p值转换为显著性标记。
    """

    if pd.isna(p_value):
        return "NA"

    if p_value < 0.0001:
        return "****"

    if p_value < 0.001:
        return "***"

    if p_value < 0.01:
        return "**"

    if p_value < 0.05:
        return "*"

    return "ns"


def get_tukey_pvalue(
    tukey_df,
    protein_name,
    temperature_1,
    temperature_2
):
    """
    从Tukey结果中提取指定蛋白、指定温度比较的校正p值。
    """

    if tukey_df.empty:
        return np.nan

    sub_df = tukey_df[
        tukey_df["Protein"] == protein_name
    ].copy()

    temperature_1 = str(temperature_1)
    temperature_2 = str(temperature_2)

    condition_1 = (
        (sub_df["group1"].astype(str) == temperature_1)
        &
        (sub_df["group2"].astype(str) == temperature_2)
    )

    condition_2 = (
        (sub_df["group1"].astype(str) == temperature_2)
        &
        (sub_df["group2"].astype(str) == temperature_1)
    )

    result = sub_df[
        condition_1 | condition_2
    ]

    if result.empty:
        return np.nan

    return float(result.iloc[0]["p-adj"])


def add_significance_bracket(
    axis,
    x1,
    x2,
    y,
    height,
    text,
    fontsize=9
):
    """
    在两组之间添加显著性括号。
    """

    axis.plot(
        [x1, x1, x2, x2],
        [y, y + height, y + height, y],
        color="black",
        linewidth=0.9,
        clip_on=False
    )

    axis.text(
        (x1 + x2) / 2,
        y + height,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize
    )


# ============================================================
# 12. 逐残基RMSF曲线
#     三次1 μs模拟均值 ± SD
# ============================================================

for protein_name in PROTEIN_ORDER:

    protein_meta = next(
        value
        for value in PROTEIN_INFO.values()
        if value["display_name"] == protein_name
    )

    optimal_temperature_C = (
        protein_meta["optimal_temperature_C"]
    )

    fig, axis = plt.subplots(
        figsize=(10, 5.8)
    )

    plotted = False

    for temperature_K in SIMULATION_TEMPERATURES:

        sub_df = residue_df[
            (
                residue_df["Protein"].astype(str)
                == protein_name
            )
            &
            (
                residue_df["Simulation_temperature_K"]
                == temperature_K
            )
        ].copy()

        if sub_df.empty:
            continue

        residue_statistics = (
            sub_df
            .groupby(
                "Residue",
                as_index=False
            )
            .agg(
                Mean_RMSF_A=(
                    "RMSF_A",
                    "mean"
                ),
                SD_RMSF_A=(
                    "RMSF_A",
                    "std"
                ),
                N_replicates=(
                    "Replicate",
                    "nunique"
                )
            )
        )

        residue_statistics["SD_RMSF_A"] = (
            residue_statistics["SD_RMSF_A"]
            .fillna(0)
        )

        x_values = (
            residue_statistics["Residue"]
            .to_numpy()
        )

        mean_values = (
            residue_statistics["Mean_RMSF_A"]
            .to_numpy()
        )

        sd_values = (
            residue_statistics["SD_RMSF_A"]
            .to_numpy()
        )

        axis.plot(
            x_values,
            mean_values,
            linewidth=1.2,
            color=TEMPERATURE_COLORS[temperature_K],
            label=f"{temperature_K} K"
        )

        axis.fill_between(
            x_values,
            np.maximum(mean_values - sd_values, 0),
            mean_values + sd_values,
            color=TEMPERATURE_COLORS[temperature_K],
            alpha=0.16,
            linewidth=0
        )

        plotted = True

    if not plotted:
        plt.close(fig)
        continue

    axis.axhline(
        FLEXIBLE_THRESHOLD_A,
        color="gray",
        linestyle="--",
        linewidth=0.9,
        label=f"Flexible threshold = {FLEXIBLE_THRESHOLD_A:.1f} Å"
    )

    axis.set_xlabel(
        "Residue number",
        fontsize=12
    )

    axis.set_ylabel(
        r"RMSF ($\mathrm{\AA}$)",
        fontsize=12
    )

    axis.set_title(
        (
            f"{protein_name}: residue-wise RMSF "
            f"from 1 μs MD simulations"
        ),
        fontsize=13
    )

    axis.legend(
        frameon=False,
        fontsize=9
    )

    axis.tick_params(
        axis="both",
        labelsize=10
    )

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / f"07_{protein_name}_RMSF_profile_1us.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR
        / f"07_{protein_name}_RMSF_profile_1us.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 13. 平均RMSF柱形图
#     柱：3次重复均值
#     误差线：重复间SD
#     散点：每次独立1 μs模拟
# ============================================================

fig, axis = plt.subplots(
    figsize=(10, 6.5)
)

x_centers = np.arange(
    len(PROTEIN_ORDER)
)

bar_width = 0.23

temperature_offsets = {
    300: -bar_width,
    325: 0,
    350: bar_width
}


for temperature_K in SIMULATION_TEMPERATURES:

    means = []
    standard_deviations = []

    for protein_name in PROTEIN_ORDER:

        row = group_summary_df[
            (
                group_summary_df["Protein"].astype(str)
                == protein_name
            )
            &
            (
                group_summary_df[
                    "Simulation_temperature_K"
                ] == temperature_K
            )
        ]

        if row.empty:
            means.append(np.nan)
            standard_deviations.append(np.nan)
        else:
            means.append(
                row.iloc[0]["Mean_RMSF_A"]
            )

            standard_deviations.append(
                row.iloc[0][
                    "SD_between_replicates_A"
                ]
            )

    positions = (
        x_centers
        + temperature_offsets[temperature_K]
    )

    axis.bar(
        positions,
        means,
        width=bar_width,
        yerr=standard_deviations,
        capsize=4,
        color=TEMPERATURE_COLORS[temperature_K],
        edgecolor="black",
        linewidth=0.8,
        label=f"{temperature_K} K",
        alpha=0.85,
        zorder=2
    )

    # 叠加三次独立模拟散点
    for protein_index, protein_name in enumerate(
        PROTEIN_ORDER
    ):

        raw_values = replicate_summary_df[
            (
                replicate_summary_df[
                    "Protein"
                ].astype(str) == protein_name
            )
            &
            (
                replicate_summary_df[
                    "Simulation_temperature_K"
                ] == temperature_K
            )
        ]["Mean_RMSF_A"].to_numpy()

        if len(raw_values) == 0:
            continue

        # 固定轻微抖动，便于展示三个重复
        jitter = np.linspace(
            -0.035,
            0.035,
            len(raw_values)
        )

        x_values = (
            protein_index
            + temperature_offsets[temperature_K]
            + jitter
        )

        axis.scatter(
            x_values,
            raw_values,
            s=25,
            facecolor="white",
            edgecolor="black",
            linewidth=0.7,
            zorder=4
        )


# ============================================================
# 14. 平均RMSF图中添加显著性
#     主要标注300 vs 350 K和325 vs 350 K
# ============================================================

all_mean_values = (
    replicate_summary_df["Mean_RMSF_A"]
)

global_max = all_mean_values.max()
global_min = all_mean_values.min()

data_range = max(
    global_max - global_min,
    0.1
)

bracket_height = data_range * 0.025
level_spacing = data_range * 0.13


for protein_index, protein_name in enumerate(
    PROTEIN_ORDER
):

    protein_values = replicate_summary_df[
        replicate_summary_df["Protein"].astype(str)
        == protein_name
    ]["Mean_RMSF_A"]

    if protein_values.empty:
        continue

    base_y = protein_values.max() + data_range * 0.08

    # 300 K vs 350 K
    p_300_350 = get_tukey_pvalue(
        temperature_tukey_df,
        protein_name,
        300,
        350
    )

    add_significance_bracket(
        axis,
        protein_index + temperature_offsets[300],
        protein_index + temperature_offsets[350],
        base_y,
        bracket_height,
        p_to_star(p_300_350)
    )

    # 325 K vs 350 K
    p_325_350 = get_tukey_pvalue(
        temperature_tukey_df,
        protein_name,
        325,
        350
    )

    add_significance_bracket(
        axis,
        protein_index + temperature_offsets[325],
        protein_index + temperature_offsets[350],
        base_y + level_spacing,
        bracket_height,
        p_to_star(p_325_350)
    )


axis.set_xticks(
    x_centers
)

# 只显示蛋白名称，不把最适温度放在横坐标
axis.set_xticklabels(
    PROTEIN_ORDER,
    fontsize=11
)

axis.set_xlabel(
    "Protein",
    fontsize=12
)

axis.set_ylabel(
    r"Mean RMSF ($\mathrm{\AA}$)",
    fontsize=12
)

axis.set_title(
    "Quantitative comparison of RMSF",
    fontsize=14
)

axis.legend(
    title="Simulation temperature",
    frameon=False,
    fontsize=10,
    title_fontsize=10
)

axis.tick_params(
    axis="y",
    labelsize=10
)

axis.spines["top"].set_visible(False)
axis.spines["right"].set_visible(False)

current_bottom, current_top = axis.get_ylim()

axis.set_ylim(
    bottom=0,
    top=current_top + data_range * 0.30
)

axis.text(
    0.01,
    -0.18,
    (
        "Bars represent mean ± SD; open circles represent "
        "three independent 1 μs MD simulations."
    ),
    transform=axis.transAxes,
    fontsize=9,
    ha="left"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "08_Mean_RMSF_bar_scatter_significance_1us.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR
    / "08_Mean_RMSF_bar_scatter_significance_1us.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. 高柔性残基比例图
#     柱：均值
#     误差线：SD
#     散点：3次独立模拟
# ============================================================

fig, axis = plt.subplots(
    figsize=(10, 6)
)


for temperature_K in SIMULATION_TEMPERATURES:

    means = []
    standard_deviations = []

    for protein_name in PROTEIN_ORDER:

        row = group_summary_df[
            (
                group_summary_df["Protein"].astype(str)
                == protein_name
            )
            &
            (
                group_summary_df[
                    "Simulation_temperature_K"
                ] == temperature_K
            )
        ]

        if row.empty:
            means.append(np.nan)
            standard_deviations.append(np.nan)
        else:
            means.append(
                row.iloc[0][
                    "Mean_flexible_residue_percent"
                ]
            )

            standard_deviations.append(
                row.iloc[0][
                    "SD_flexible_residue_percent"
                ]
            )

    positions = (
        x_centers
        + temperature_offsets[temperature_K]
    )

    axis.bar(
        positions,
        means,
        width=bar_width,
        yerr=standard_deviations,
        capsize=4,
        color=TEMPERATURE_COLORS[temperature_K],
        edgecolor="black",
        linewidth=0.8,
        label=f"{temperature_K} K",
        alpha=0.85,
        zorder=2
    )

    for protein_index, protein_name in enumerate(
        PROTEIN_ORDER
    ):

        raw_values = replicate_summary_df[
            (
                replicate_summary_df[
                    "Protein"
                ].astype(str) == protein_name
            )
            &
            (
                replicate_summary_df[
                    "Simulation_temperature_K"
                ] == temperature_K
            )
        ]["Flexible_residue_percent"].to_numpy()

        if len(raw_values) == 0:
            continue

        jitter = np.linspace(
            -0.035,
            0.035,
            len(raw_values)
        )

        axis.scatter(
            (
                protein_index
                + temperature_offsets[temperature_K]
                + jitter
            ),
            raw_values,
            s=25,
            facecolor="white",
            edgecolor="black",
            linewidth=0.7,
            zorder=4
        )


axis.set_xticks(
    x_centers
)

axis.set_xticklabels(
    PROTEIN_ORDER,
    fontsize=11
)

axis.set_xlabel(
    "Protein",
    fontsize=12
)

axis.set_ylabel(
    (
        f"Residues with RMSF > "
        f"{FLEXIBLE_THRESHOLD_A:.1f} Å (%)"
    ),
    fontsize=12
)

axis.set_title(
    "Proportion of highly flexible residues",
    fontsize=14
)

axis.legend(
    title="Simulation temperature",
    frameon=False,
    fontsize=10,
    title_fontsize=10
)

axis.spines["top"].set_visible(False)
axis.spines["right"].set_visible(False)

axis.text(
    0.01,
    -0.18,
    (
        "Bars represent mean ± SD; open circles represent "
        "three independent 1 μs MD simulations."
    ),
    transform=axis.transAxes,
    fontsize=9,
    ha="left"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "09_Flexible_residue_percentage_1us.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR
    / "09_Flexible_residue_percentage_1us.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 16. 连续高柔性残基区段
# ============================================================

def find_continuous_regions(residue_numbers):
    """
    将连续残基编号转换为区间。

    例如：
    [10, 11, 12, 20, 21]
    转换为：
    [(10, 12), (20, 21)]
    """

    if not residue_numbers:
        return []

    residue_numbers = sorted(
        set(residue_numbers)
    )

    regions = []

    start = residue_numbers[0]
    previous = residue_numbers[0]

    for residue in residue_numbers[1:]:

        if residue == previous + 1:
            previous = residue

        else:
            regions.append(
                (start, previous)
            )

            start = residue
            previous = residue

    regions.append(
        (start, previous)
    )

    return regions


flexible_region_rows = []


for protein_name in PROTEIN_ORDER:

    for temperature_K in SIMULATION_TEMPERATURES:

        sub_df = residue_df[
            (
                residue_df["Protein"].astype(str)
                == protein_name
            )
            &
            (
                residue_df[
                    "Simulation_temperature_K"
                ] == temperature_K
            )
        ].copy()

        if sub_df.empty:
            continue

        residue_statistics = (
            sub_df
            .groupby(
                "Residue",
                as_index=False
            )
            .agg(
                Mean_RMSF_A=(
                    "RMSF_A",
                    "mean"
                ),
                SD_RMSF_A=(
                    "RMSF_A",
                    "std"
                )
            )
        )

        flexible_residues = residue_statistics.loc[
            residue_statistics["Mean_RMSF_A"]
            > FLEXIBLE_THRESHOLD_A,
            "Residue"
        ].tolist()

        regions = find_continuous_regions(
            flexible_residues
        )

        for start_residue, end_residue in regions:

            region_data = residue_statistics[
                residue_statistics["Residue"].between(
                    start_residue,
                    end_residue
                )
            ]

            max_region_index = (
                region_data["Mean_RMSF_A"].idxmax()
            )

            flexible_region_rows.append(
                {
                    "Protein": protein_name,
                    "Simulation_temperature_K": (
                        temperature_K
                    ),
                    "Start_residue": start_residue,
                    "End_residue": end_residue,
                    "Region_length": (
                        end_residue
                        - start_residue
                        + 1
                    ),
                    "Region_mean_RMSF_A": (
                        region_data[
                            "Mean_RMSF_A"
                        ].mean()
                    ),
                    "Region_max_RMSF_A": (
                        region_data[
                            "Mean_RMSF_A"
                        ].max()
                    ),
                    "Residue_with_maximum_RMSF": int(
                        region_data.loc[
                            max_region_index,
                            "Residue"
                        ]
                    )
                }
            )


flexible_region_df = pd.DataFrame(
    flexible_region_rows
)

flexible_region_df.to_csv(
    OUTPUT_DIR
    / "10_Highly_flexible_residue_regions_1us.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 17. 导出Excel总结果
# ============================================================

excel_path = (
    OUTPUT_DIR
    / "RMSF_quantitative_results_1us.xlsx"
)


with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    replicate_summary_df.to_excel(
        writer,
        sheet_name="Replicate statistics",
        index=False
    )

    group_summary_df.to_excel(
        writer,
        sheet_name="Group summary",
        index=False
    )

    residue_df.to_excel(
        writer,
        sheet_name="All residue RMSF",
        index=False
    )

    anova_table.reset_index().to_excel(
        writer,
        sheet_name="Two-way ANOVA",
        index=False
    )

    if not temperature_tukey_df.empty:
        temperature_tukey_df.to_excel(
            writer,
            sheet_name="Temperature Tukey",
            index=False
        )

    if not protein_tukey_df.empty:
        protein_tukey_df.to_excel(
            writer,
            sheet_name="Protein Tukey",
            index=False
        )

    flexible_region_df.to_excel(
        writer,
        sheet_name="Flexible regions",
        index=False
    )


# ============================================================
# 18. 缺失文件和失败文件
# ============================================================

if missing_files:

    pd.DataFrame(
        {
            "Missing_file": missing_files
        }
    ).to_csv(
        OUTPUT_DIR / "Missing_RMSF_files.csv",
        index=False,
        encoding="utf-8-sig"
    )


if failed_files:

    pd.DataFrame(
        failed_files
    ).to_csv(
        OUTPUT_DIR / "Failed_RMSF_files.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 19. 完成提示
# ============================================================

expected_file_number = (
    len(PROTEIN_INFO)
    * len(SIMULATION_TEMPERATURES)
    * len(REPLICATES)
)


print("\n==============================================")
print("1 μs RMSF定量分析完成")
print("==============================================")
print(f"结果目录：{OUTPUT_DIR}")
print(f"理论文件总数：{expected_file_number}")
print(f"成功读取文件数：{len(replicate_summary_df)}")
print(f"缺失文件数：{len(missing_files)}")
print(f"读取失败文件数：{len(failed_files)}")
print(f"Excel结果：{excel_path}")
print("RMSF输出单位：Å")
print(
    f"高柔性残基阈值："
    f"{FLEXIBLE_THRESHOLD_A:.1f} Å"
)
print("==============================================")