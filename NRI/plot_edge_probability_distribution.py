# -*- coding: utf-8 -*-
"""
plot_edge_probability_distribution.py

读取3种蛋白（BsBgl1A、9UPT、LQBG8）在300/325/350 K下的
out_probs_train.npy，生成：
- 9张单条件Histogram
- 3张蛋白内三温度叠加Histogram
- 3张CDF
- 3张阈值敏感性曲线
- 1张所有条件超过阈值边比例图
- 1个汇总CSV

默认总有边概率 = 1 - P(no-edge)，适用于class 0为无边、其余class为不同有边类型。
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(r"D:/GH1/nri")
OUTPUT_DIR = ROOT_DIR / "edge_probability_distribution_results"
SPLIT = "train"
EDGE_THRESHOLD = 0.1
SAMPLE_CHUNK_SIZE = 16
HIST_BINS = 100

PROTEIN_ORDER = ["BsBgl1A", "9UPT", "LQBG8"]
TEMPERATURE_ORDER = [300, 325, 350]
PROTEIN_ALIASES = {
    "bsm": "BsBgl1A", "bsbgl1a": "BsBgl1A", "bs": "BsBgl1A",
    "9upt": "9UPT", "upt": "9UPT",
    "lq": "LQBG8", "lqbg8": "LQBG8",
}

# 概率模式：
# "one_minus_no_edge" -> 1 - P(class0)
# "single_class"      -> 取某一类别
PROBABILITY_MODE = "one_minus_no_edge"
NO_EDGE_CLASS_INDEX = 0
EDGE_CLASS_INDEX = 1

THRESHOLD_WINDOW = (0.08, 0.12)
SENSITIVITY_THRESHOLDS = np.arange(0.02, 0.301, 0.01)


def find_files():
    return sorted(ROOT_DIR.rglob(f"out_probs_{SPLIT}.npy"))


def parse_condition(path: Path):
    parts = [p.lower() for p in path.parts]
    protein = "unknown"
    for part in parts:
        for alias, canonical in PROTEIN_ALIASES.items():
            if alias == part or alias in part:
                protein = canonical
                break
        if protein != "unknown":
            break

    temperature = None
    for part in parts:
        m = re.search(r"(?<!\d)(300|325|350)(?:k)?(?!\d)", part)
        if m:
            temperature = int(m.group(1))
            break
    return protein, temperature


def extract_edge_probability(class_array: np.ndarray) -> np.ndarray:
    if PROBABILITY_MODE == "one_minus_no_edge":
        p = 1.0 - class_array[..., NO_EDGE_CLASS_INDEX]
    elif PROBABILITY_MODE == "single_class":
        p = class_array[..., EDGE_CLASS_INDEX]
    else:
        raise ValueError("PROBABILITY_MODE设置错误")
    return np.clip(p, 0.0, 1.0)


def mean_edge_probabilities(path: Path):
    arr = np.load(path, mmap_mode="r")
    info = {"array_shape": str(arr.shape), "n_samples": 1, "n_classes": None}

    if arr.ndim == 3 and arr.shape[-1] <= 10:
        n_samples, n_edges, n_classes = arr.shape
        total = np.zeros(n_edges, dtype=np.float64)
        for start in range(0, n_samples, SAMPLE_CHUNK_SIZE):
            stop = min(start + SAMPLE_CHUNK_SIZE, n_samples)
            chunk = np.asarray(arr[start:stop], dtype=np.float64)
            total += extract_edge_probability(chunk).sum(axis=0)
        probs = total / n_samples
        info.update({"n_samples": n_samples, "n_classes": n_classes})

    elif arr.ndim == 2 and arr.shape[-1] <= 10:
        probs = extract_edge_probability(np.asarray(arr, dtype=np.float64))
        info.update({"n_samples": 1, "n_classes": arr.shape[-1]})

    elif arr.ndim == 2 and arr.shape[0] != arr.shape[1]:
        probs = np.asarray(arr, dtype=np.float64).mean(axis=0)
        info.update({"n_samples": arr.shape[0], "n_classes": None})

    elif arr.ndim == 1:
        probs = np.asarray(arr, dtype=np.float64)

    else:
        raise ValueError(f"暂不支持数组shape={arr.shape}")

    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    probs = probs[np.isfinite(probs)]
    return np.clip(probs, 0.0, 1.0), info


def summarize(probs: np.ndarray):
    q = np.quantile(probs, [0.01,0.05,0.10,0.25,0.50,0.75,0.90,0.95,0.99])
    lo, hi = THRESHOLD_WINDOW
    return {
        "mean": float(np.mean(probs)),
        "sd": float(np.std(probs, ddof=1)),
        "median": float(np.median(probs)),
        "q01": float(q[0]), "q05": float(q[1]), "q10": float(q[2]),
        "q25": float(q[3]), "q50": float(q[4]), "q75": float(q[5]),
        "q90": float(q[6]), "q95": float(q[7]), "q99": float(q[8]),
        "fraction_ge_threshold": float(np.mean(probs >= EDGE_THRESHOLD)),
        "percent_ge_threshold": float(np.mean(probs >= EDGE_THRESHOLD) * 100.0),
        "percent_0.08_to_0.12": float(np.mean((probs >= lo) & (probs <= hi)) * 100.0),
        "percent_0.08_to_below_0.10": float(np.mean((probs >= lo) & (probs < EDGE_THRESHOLD)) * 100.0),
        "percent_0.10_to_0.12": float(np.mean((probs >= EDGE_THRESHOLD) & (probs <= hi)) * 100.0),
    }


def plot_single_hist(probs, protein, temp, out):
    fig, ax = plt.subplots(figsize=(7,5.2))
    ax.hist(probs, bins=HIST_BINS, range=(0,1), alpha=0.85)
    ax.axvline(EDGE_THRESHOLD, linestyle="--", linewidth=1.8,
               label=f"Threshold = {EDGE_THRESHOLD}")
    frac = np.mean(probs >= EDGE_THRESHOLD) * 100
    ax.text(0.97, 0.94, f"Edges ≥ {EDGE_THRESHOLD}: {frac:.2f}%",
            transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel("Mean edge probability")
    ax.set_ylabel("Number of directed edges")
    ax.set_title(f"{protein}, {temp} K")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=600); plt.close(fig)


def plot_overlay_hist(data, protein, out):
    fig, ax = plt.subplots(figsize=(7.5,5.5))
    for temp in TEMPERATURE_ORDER:
        if temp in data:
            ax.hist(data[temp], bins=HIST_BINS, range=(0,1), density=True,
                    histtype="step", linewidth=1.8, label=f"{temp} K")
    ax.axvline(EDGE_THRESHOLD, linestyle="--", linewidth=1.8,
               label=f"Threshold = {EDGE_THRESHOLD}")
    ax.set_xlabel("Mean edge probability")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{protein}: edge-probability distributions")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=600); plt.close(fig)


def plot_cdf(data, protein, out):
    fig, ax = plt.subplots(figsize=(7.5,5.5))
    for temp in TEMPERATURE_ORDER:
        if temp in data:
            x = np.sort(data[temp])
            y = np.arange(1, len(x)+1) / len(x)
            ax.plot(x, y, linewidth=1.8, label=f"{temp} K")
    ax.axvline(EDGE_THRESHOLD, linestyle="--", linewidth=1.8,
               label=f"Threshold = {EDGE_THRESHOLD}")
    ax.set_xlabel("Mean edge probability")
    ax.set_ylabel("Cumulative fraction of directed edges")
    ax.set_title(f"{protein}: edge-probability CDF")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=600); plt.close(fig)


def plot_threshold_sensitivity(data, protein, out):
    fig, ax = plt.subplots(figsize=(7.5,5.5))
    for temp in TEMPERATURE_ORDER:
        if temp in data:
            fractions = [np.mean(data[temp] >= t) for t in SENSITIVITY_THRESHOLDS]
            ax.plot(SENSITIVITY_THRESHOLDS, fractions, linewidth=1.8,
                    label=f"{temp} K")
    ax.axvline(EDGE_THRESHOLD, linestyle="--", linewidth=1.8,
               label=f"Selected threshold = {EDGE_THRESHOLD}")
    ax.set_xlabel("Edge-probability threshold")
    ax.set_ylabel("Fraction of retained directed edges")
    ax.set_title(f"{protein}: threshold sensitivity")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=600); plt.close(fig)


def plot_all_conditions(summary_df, out):
    df = summary_df.copy()
    df["protein"] = pd.Categorical(df["protein"], PROTEIN_ORDER, ordered=True)
    df["temperature"] = pd.Categorical(df["temperature"], TEMPERATURE_ORDER, ordered=True)
    df = df.sort_values(["protein","temperature"])
    labels = [f"{r['protein']}\n{int(r['temperature'])} K" for _, r in df.iterrows()]
    vals = df["percent_ge_threshold"].to_numpy(float)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11,6))
    ax.bar(x, vals)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel(f"Directed edges ≥ {EDGE_THRESHOLD} (%)")
    ax.set_title("Fraction of retained NRI edges")
    proteins = df["protein"].astype(str).tolist()
    for i in range(1, len(proteins)):
        if proteins[i] != proteins[i-1]:
            ax.axvline(i-0.5, linestyle="--", linewidth=1, alpha=0.5)
    fig.tight_layout(); fig.savefig(out, dpi=600); plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    single_dir = OUTPUT_DIR / "single_condition_histograms"
    compare_dir = OUTPUT_DIR / "protein_comparison_plots"
    single_dir.mkdir(exist_ok=True); compare_dir.mkdir(exist_ok=True)

    files = find_files()
    if not files:
        raise FileNotFoundError(f"在{ROOT_DIR}下未找到out_probs_{SPLIT}.npy")

    all_probs = {p:{} for p in PROTEIN_ORDER}
    rows = []

    for path in files:
        protein, temp = parse_condition(path)
        if protein not in PROTEIN_ORDER or temp not in TEMPERATURE_ORDER:
            continue
        print(f"处理 {protein}, {temp} K: {path}")
        probs, info = mean_edge_probabilities(path)
        all_probs[protein][temp] = probs
        np.save(OUTPUT_DIR / f"{protein}_{temp}K_mean_edge_probability.npy", probs)
        row = {"protein": protein, "temperature": temp, "split": SPLIT,
               "source_file": str(path), "probability_mode": PROBABILITY_MODE,
               "edge_threshold": EDGE_THRESHOLD, **info, **summarize(probs)}
        rows.append(row)
        plot_single_hist(probs, protein, temp,
                         single_dir / f"{protein}_{temp}K_edge_probability_histogram.png")

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        raise RuntimeError("没有成功识别任何蛋白和温度")
    summary_df.to_csv(OUTPUT_DIR / "edge_probability_summary.csv", index=False)

    for protein in PROTEIN_ORDER:
        if not all_probs[protein]:
            continue
        plot_overlay_hist(all_probs[protein], protein,
                          compare_dir / f"{protein}_edge_probability_histogram_all_temperatures.png")
        plot_cdf(all_probs[protein], protein,
                 compare_dir / f"{protein}_edge_probability_CDF.png")
        plot_threshold_sensitivity(all_probs[protein], protein,
                                   compare_dir / f"{protein}_threshold_sensitivity.png")

    plot_all_conditions(summary_df,
                        OUTPUT_DIR / "fraction_edges_above_threshold_all_conditions.png")

    print(f"\n完成，结果位于：{OUTPUT_DIR}")
    print("重点文件：edge_probability_summary.csv、3张CDF、3张threshold_sensitivity图")


if __name__ == "__main__":
    main()
