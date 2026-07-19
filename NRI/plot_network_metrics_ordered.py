# -*- coding: utf-8 -*-
"""
plot_network_metrics_ordered.py

读取 network_metrics_all_conditions.csv，
按固定顺序绘制网络指标：

1. BsBgl1A
2. 9UPT
3. LQBG8

每个蛋白内部按温度顺序：
300 K → 325 K → 350 K

默认只绘制 train split。

依赖：
pip install pandas matplotlib
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. 用户设置
# ============================================================

# 修改为实际CSV路径
INPUT_CSV = Path(
    r"D:/GH1/nri/network_metrics_results/network_metrics_all_conditions.csv"
)

# 输出目录
OUTPUT_DIR = INPUT_CSV.parent / "ordered_plots"

# 只绘制train split
SPLIT_TO_PLOT = "train"

# 蛋白显示顺序
PROTEIN_ORDER = [
    "BsBgl1A",
    "9UPT",
    "LQBG8",
]

# 温度显示顺序
TEMPERATURE_ORDER = [
    300,
    325,
    350,
]

# 指标及纵轴名称
METRICS = {
    "network_density": "Directed network density",
    "average_total_degree": "Average total degree",
    "average_total_strength_thresholded":
        "Average weighted node strength",
}


# ============================================================
# 2. 数据整理
# ============================================================

def load_and_order_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{csv_path}"
        )

    df = pd.read_csv(csv_path)

    required_columns = {
        "protein",
        "temperature",
        "split",
        *METRICS.keys(),
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "CSV缺少以下列："
            + ", ".join(sorted(missing_columns))
        )

    # 只保留指定split
    df = df[
        df["split"].astype(str).str.lower()
        == SPLIT_TO_PLOT.lower()
    ].copy()

    # 只保留3种目标蛋白
    df = df[
        df["protein"].isin(PROTEIN_ORDER)
    ].copy()

    # 温度转成数值
    df["temperature"] = pd.to_numeric(
        df["temperature"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["temperature"]
    )

    df["temperature"] = df[
        "temperature"
    ].astype(int)

    # 只保留目标温度
    df = df[
        df["temperature"].isin(
            TEMPERATURE_ORDER
        )
    ].copy()

    # 分类排序
    df["protein"] = pd.Categorical(
        df["protein"],
        categories=PROTEIN_ORDER,
        ordered=True,
    )

    df["temperature"] = pd.Categorical(
        df["temperature"],
        categories=TEMPERATURE_ORDER,
        ordered=True,
    )

    df = df.sort_values(
        ["protein", "temperature"]
    ).reset_index(drop=True)

    return df


# ============================================================
# 3. 绘图
# ============================================================

def make_condition_labels(
    df: pd.DataFrame,
) -> list[str]:
    labels = []

    for _, row in df.iterrows():
        protein = str(row["protein"])
        temperature = int(row["temperature"])
        labels.append(
            f"{protein}\n{temperature} K"
        )

    return labels


def add_group_separators(
    ax,
    df: pd.DataFrame,
) -> None:
    """
    在不同蛋白组之间添加竖直分隔线。
    """
    proteins = df["protein"].astype(str).tolist()

    for index in range(1, len(proteins)):
        if proteins[index] != proteins[index - 1]:
            ax.axvline(
                index - 0.5,
                linestyle="--",
                linewidth=1,
                alpha=0.5,
            )


def plot_metric(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    labels = make_condition_labels(df)
    values = df[metric].astype(float).to_numpy()
    x = np.arange(len(df))

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(
        x,
        values,
        width=0.75,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=35,
        ha="right",
    )

    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{ylabel} across NRI conditions "
        f"({SPLIT_TO_PLOT} split)"
    )

    add_group_separators(
        ax,
        df,
    )

    ax.tick_params(
        direction="out"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=600,
    )

    plt.close(fig)


def plot_grouped_by_temperature(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """
    另一种更适合论文比较的布局：
    x轴为温度，每个温度下依次显示
    BsBgl1A、9UPT、LQBG8。
    """
    figure, axis = plt.subplots(
        figsize=(8.5, 5.8)
    )

    temperatures = TEMPERATURE_ORDER
    proteins = PROTEIN_ORDER

    x = np.arange(
        len(temperatures)
    )

    bar_width = 0.24

    for protein_index, protein in enumerate(
        proteins
    ):
        protein_values = []

        for temperature in temperatures:
            matched = df[
                (
                    df["protein"].astype(str)
                    == protein
                )
                &
                (
                    df["temperature"].astype(int)
                    == temperature
                )
            ]

            if matched.empty:
                protein_values.append(
                    np.nan
                )
            else:
                protein_values.append(
                    float(
                        matched.iloc[0][metric]
                    )
                )

        offset = (
            protein_index
            - (len(proteins) - 1) / 2
        ) * bar_width

        axis.bar(
            x + offset,
            protein_values,
            width=bar_width,
            label=protein,
        )

    axis.set_xticks(x)
    axis.set_xticklabels(
        [
            f"{temperature} K"
            for temperature in temperatures
        ]
    )

    axis.set_xlabel("Temperature")
    axis.set_ylabel(ylabel)
    axis.set_title(
        f"{ylabel} across proteins "
        f"({SPLIT_TO_PLOT} split)"
    )

    axis.legend(
        frameon=False
    )

    axis.tick_params(
        direction="out"
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=600,
    )

    plt.close(figure)


# ============================================================
# 4. 输出排序后的表格
# ============================================================

def save_ordered_table(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    columns = [
        "protein",
        "temperature",
        "split",
        "network_density",
        "average_total_degree",
        "average_total_strength_thresholded",
    ]

    output_df = df[
        columns
    ].copy()

    output_df["protein"] = output_df[
        "protein"
    ].astype(str)

    output_df["temperature"] = output_df[
        "temperature"
    ].astype(int)

    output_df.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# 5. 主程序
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = load_and_order_data(
        INPUT_CSV
    )

    if dataframe.empty:
        raise ValueError(
            "筛选后没有可绘制的数据。"
            "请检查protein、temperature和split名称。"
        )

    print(
        "\n绘图顺序："
    )

    print(
        dataframe[
            [
                "protein",
                "temperature",
                "split",
            ]
        ].to_string(
            index=False
        )
    )

    save_ordered_table(
        dataframe,
        OUTPUT_DIR
        / "network_metrics_ordered.csv",
    )

    for metric, ylabel in METRICS.items():
        plot_metric(
            df=dataframe,
            metric=metric,
            ylabel=ylabel,
            output_path=(
                OUTPUT_DIR
                / f"{metric}_protein_first_order.png"
            ),
        )

        plot_grouped_by_temperature(
            df=dataframe,
            metric=metric,
            ylabel=ylabel,
            output_path=(
                OUTPUT_DIR
                / f"{metric}_grouped_by_temperature.png"
            ),
        )

    print(
        "\n完成。输出目录："
        f"{OUTPUT_DIR}"
    )

    print(
        "\n生成文件："
    )

    print(
        "1. network_metrics_ordered.csv"
    )

    for metric in METRICS:
        print(
            f"2. {metric}_protein_first_order.png"
        )
        print(
            f"3. {metric}_grouped_by_temperature.png"
        )


if __name__ == "__main__":
    main()
