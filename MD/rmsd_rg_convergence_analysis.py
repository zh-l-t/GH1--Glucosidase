# -*- coding: utf-8 -*-
r"""
RMSD / Rg convergence and block analysis for three proteins and three temperatures.

Expected directory structure
----------------------------
D:\GH1\trj
├─ bsm
│  ├─ 300
│  │  ├─ rmsd1.xvg, rmsd2.xvg, rmsd3.xvg
│  │  └─ R1-rg.xvg, R2-rg.xvg, R3-rg.xvg
│  ├─ 325
│  └─ 350
├─ 9upt
└─ lqm

Outputs
-------
results_convergence/
├─ tables/
│  ├─ all_block_statistics.csv
│  ├─ all_convergence_summary.csv
│  └─ one CSV for every protein/temperature/metric
└─ figures/
   ├─ RMSD_mean_SD_300K.png
   ├─ Rg_mean_SD_300K.png
   ├─ RMSD_block_analysis_300K.png
   ├─ Rg_block_analysis_300K.png
   ├─ RMSD_cumulative_mean_300K.png
   └─ ... for 325 K and 350 K

Convergence criteria used in the summary table
----------------------------------------------
1. Relative difference between the final two block means <= 5%
2. Relative drift of the cumulative mean over the final 20% <= 5%
3. Absolute normalized slope over the final 50% <= 0.05 per trajectory

These thresholds are configurable below and should be reported as operational
criteria rather than as universal physical laws.
"""

from pathlib import Path
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================
# 1. USER CONFIGURATION
# =========================

ROOT_DIR = Path(r"D:\GH1\trj")

PROTEINS = {
    "bsm": {
        "label": "BsBgl1A",
        "color": "#2F73D9",   # reference-like blue
    },
    "9upt": {
        "label": "9UPT",
        "color": "#7650B8",   # soft purple
    },
    "lqm": {
        "label": "LQBG8",
        "color": "#E34234",   # reference-like red
    },
}

TEMPERATURES = [300, 325, 350]

METRICS = {
    "RMSD": {
        "files": ["rmsd1.xvg", "rmsd2.xvg", "rmsd3.xvg"],
        "ylabel": "Backbone RMSD (nm)",
    },
    "Rg": {
        "files": ["R1-rg.xvg", "R2-rg.xvg", "R3-rg.xvg"],
        "ylabel": "Radius of gyration, Rg (nm)",
    },
}

# Time handling:
# "auto" detects whether the XVG first column is in ps, ns, or microseconds
# by comparing its trajectory duration with EXPECTED_DURATION_NS.
# For a 1 microsecond simulation, EXPECTED_DURATION_NS should be 1000.
TIME_INPUT_UNIT = "auto"
EXPECTED_DURATION_NS = 1000.0

# Number of equal-duration blocks per trajectory.
N_BLOCKS = 5

# Fraction of the trajectory used for the final linear-drift estimate.
FINAL_SLOPE_FRACTION = 0.50

# Fraction used to assess stabilization of the cumulative mean.
FINAL_CUMULATIVE_FRACTION = 0.20

# Operational convergence thresholds.
MAX_LAST_BLOCK_DIFF_PCT = 5.0
MAX_CUMULATIVE_DRIFT_PCT = 5.0
MAX_NORMALIZED_SLOPE = 0.05

# Plot options.
DPI = 600
FIGURE_FORMAT = "png"
SHOW_INDIVIDUAL_REPLICATES = True

OUTPUT_DIR = ROOT_DIR / "results_convergence"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"


# =========================
# 2. DATA READING
# =========================

def read_xvg(filepath: Path) -> pd.DataFrame:
    """Read the first two numeric columns of a GROMACS XVG file."""
    rows = []

    with filepath.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()

            if not line or line.startswith(("#", "@")):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            try:
                time_value = float(parts[0])
                observable = float(parts[1])
            except ValueError:
                continue

            if np.isfinite(time_value) and np.isfinite(observable):
                rows.append((time_value, observable))

    if not rows:
        raise ValueError(f"No valid numeric data were read from: {filepath}")

    data = pd.DataFrame(rows, columns=["time_raw", "value"])
    data = data.drop_duplicates(subset="time_raw", keep="first")
    data = data.sort_values("time_raw").reset_index(drop=True)
    return data


def convert_time_to_ns(time_raw: np.ndarray, filepath: Path | None = None) -> np.ndarray:
    """
    Convert the XVG time column to ns.

    In automatic mode, the function tests three common possibilities:
    raw values are ps, ns, or microseconds. It selects the conversion whose
    resulting duration is closest to EXPECTED_DURATION_NS.

    Examples for a 1 microsecond trajectory:
    - raw maximum about 1,000,000 -> ps -> 1,000 ns
    - raw maximum about 1,000     -> ns -> 1,000 ns
    - raw maximum about 1         -> us -> 1,000 ns
    """
    unit = TIME_INPUT_UNIT.lower().strip()
    raw = np.asarray(time_raw, dtype=float)

    if unit == "ps":
        converted = raw / 1000.0
        detected = "ps"
    elif unit == "ns":
        converted = raw.copy()
        detected = "ns"
    elif unit in {"us", "µs", "μs"}:
        converted = raw * 1000.0
        detected = "us"
    elif unit == "auto":
        raw_duration = float(np.nanmax(raw) - np.nanmin(raw))
        if raw_duration <= 0:
            raise ValueError("The XVG time column has zero or negative duration.")

        candidates = {
            "ps": raw_duration / 1000.0,
            "ns": raw_duration,
            "us": raw_duration * 1000.0,
        }

        detected = min(
            candidates,
            key=lambda key: abs(
                np.log10(max(candidates[key], 1e-15))
                - np.log10(EXPECTED_DURATION_NS)
            ),
        )

        if detected == "ps":
            converted = raw / 1000.0
        elif detected == "ns":
            converted = raw.copy()
        else:
            converted = raw * 1000.0
    else:
        raise ValueError(
            "TIME_INPUT_UNIT must be 'auto', 'ps', 'ns', or 'us'."
        )

    converted_duration = float(np.nanmax(converted) - np.nanmin(converted))
    source = str(filepath) if filepath is not None else "current XVG file"
    print(
        f"  Time unit for {source}: detected/selected {detected}; "
        f"duration = {converted_duration:.3f} ns"
    )

    return converted


def load_replicates(protein_key: str, temperature: int, metric: str) -> list[pd.DataFrame]:
    """Load three replicate XVG files for one condition."""
    condition_dir = ROOT_DIR / protein_key / str(temperature)
    filenames = METRICS[metric]["files"]

    replicates = []
    missing = []

    for replicate_number, filename in enumerate(filenames, start=1):
        filepath = condition_dir / filename

        if not filepath.exists():
            missing.append(str(filepath))
            continue

        df = read_xvg(filepath)
        df["time_ns"] = convert_time_to_ns(df["time_raw"].to_numpy(), filepath)
        df["replicate"] = replicate_number
        replicates.append(df[["time_ns", "value", "replicate"]])

    if missing:
        raise FileNotFoundError(
            "The following required files were not found:\n" + "\n".join(missing)
        )

    return replicates


def align_replicates(replicates: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Interpolate all replicates onto a common overlapping time grid.

    The common grid uses the replicate with the fewest points within the shared
    time interval, thereby avoiding extrapolation.
    """
    common_start = max(df["time_ns"].min() for df in replicates)
    common_end = min(df["time_ns"].max() for df in replicates)

    if common_end <= common_start:
        raise ValueError("The replicate trajectories do not share an overlapping time range.")

    clipped = [
        df[(df["time_ns"] >= common_start) & (df["time_ns"] <= common_end)].copy()
        for df in replicates
    ]

    reference = min(clipped, key=len)
    common_time = reference["time_ns"].to_numpy()

    result = pd.DataFrame({"time_ns": common_time})

    for i, df in enumerate(clipped, start=1):
        x = df["time_ns"].to_numpy()
        y = df["value"].to_numpy()
        result[f"rep{i}"] = np.interp(common_time, x, y)

    rep_columns = [f"rep{i}" for i in range(1, len(replicates) + 1)]
    result["mean"] = result[rep_columns].mean(axis=1)
    result["sd"] = result[rep_columns].std(axis=1, ddof=1)

    return result


# =========================
# 3. BLOCK AND CONVERGENCE ANALYSIS
# =========================

def assign_equal_time_blocks(time_ns: np.ndarray, n_blocks: int) -> np.ndarray:
    """Assign every observation to one of n equal-duration blocks."""
    start = float(np.min(time_ns))
    end = float(np.max(time_ns))

    if end <= start:
        raise ValueError("Trajectory duration must be greater than zero.")

    edges = np.linspace(start, end, n_blocks + 1)

    # np.digitize gives 1...n_blocks; right=False keeps the final endpoint
    # from creating an extra block after clipping.
    block_id = np.digitize(time_ns, edges[1:-1], right=False) + 1
    return np.clip(block_id, 1, n_blocks)


def calculate_block_statistics(
    aligned: pd.DataFrame,
    protein_key: str,
    temperature: int,
    metric: str,
) -> pd.DataFrame:
    """Calculate block mean, SD, SEM and CV for each replicate."""
    rows = []
    rep_columns = [column for column in aligned.columns if column.startswith("rep")]
    block_ids = assign_equal_time_blocks(aligned["time_ns"].to_numpy(), N_BLOCKS)

    for rep_column in rep_columns:
        replicate_number = int(rep_column.replace("rep", ""))
        values = aligned[rep_column].to_numpy()

        for block_number in range(1, N_BLOCKS + 1):
            mask = block_ids == block_number
            block_time = aligned.loc[mask, "time_ns"].to_numpy()
            block_values = values[mask]

            if block_values.size == 0:
                continue

            block_mean = float(np.mean(block_values))
            block_sd = float(np.std(block_values, ddof=1)) if block_values.size > 1 else np.nan
            block_sem = block_sd / math.sqrt(block_values.size) if block_values.size > 1 else np.nan
            block_cv_pct = (
                100.0 * block_sd / abs(block_mean)
                if np.isfinite(block_sd) and abs(block_mean) > 1e-12
                else np.nan
            )

            rows.append(
                {
                    "protein_key": protein_key,
                    "protein": PROTEINS[protein_key]["label"],
                    "temperature_K": temperature,
                    "metric": metric,
                    "replicate": replicate_number,
                    "block": block_number,
                    "block_start_ns": float(block_time.min()),
                    "block_end_ns": float(block_time.max()),
                    "n_points": int(block_values.size),
                    "block_mean": block_mean,
                    "block_sd": block_sd,
                    "block_sem": block_sem,
                    "block_cv_pct": block_cv_pct,
                }
            )

    return pd.DataFrame(rows)


def linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Return the least-squares slope of y versus x."""
    if len(x) < 2 or np.allclose(x, x[0]):
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def calculate_replicate_convergence(
    aligned: pd.DataFrame,
    block_stats: pd.DataFrame,
    protein_key: str,
    temperature: int,
    metric: str,
) -> pd.DataFrame:
    """
    Quantify convergence for every replicate.

    Reported diagnostics:
    - difference between the final two block means
    - cumulative-mean drift over the final 20%
    - normalized linear slope over the final 50%
    """
    rows = []
    time_ns = aligned["time_ns"].to_numpy()
    duration_ns = float(time_ns.max() - time_ns.min())
    rep_columns = [column for column in aligned.columns if column.startswith("rep")]

    for rep_column in rep_columns:
        replicate_number = int(rep_column.replace("rep", ""))
        values = aligned[rep_column].to_numpy()
        overall_mean = float(np.mean(values))
        overall_sd = float(np.std(values, ddof=1))

        current_blocks = block_stats[
            block_stats["replicate"].eq(replicate_number)
        ].sort_values("block")

        if len(current_blocks) < 2:
            raise ValueError("At least two populated blocks are required.")

        penultimate_mean = float(current_blocks.iloc[-2]["block_mean"])
        final_mean = float(current_blocks.iloc[-1]["block_mean"])

        denominator = max(abs(final_mean), 1e-12)
        last_block_diff_pct = 100.0 * abs(final_mean - penultimate_mean) / denominator

        cumulative_mean = np.cumsum(values) / np.arange(1, len(values) + 1)
        final_cum_start_index = max(
            0,
            int(np.floor(len(values) * (1.0 - FINAL_CUMULATIVE_FRACTION)))
        )
        cumulative_start = float(cumulative_mean[final_cum_start_index])
        cumulative_end = float(cumulative_mean[-1])
        cumulative_drift_pct = (
            100.0 * abs(cumulative_end - cumulative_start)
            / max(abs(cumulative_end), 1e-12)
        )

        slope_start_index = max(
            0,
            int(np.floor(len(values) * (1.0 - FINAL_SLOPE_FRACTION)))
        )
        final_time = time_ns[slope_start_index:]
        final_values = values[slope_start_index:]
        slope_per_ns = linear_slope(final_time, final_values)

        # Dimensionless drift across one full trajectory, normalized by mean.
        normalized_slope = (
            abs(slope_per_ns) * duration_ns / max(abs(overall_mean), 1e-12)
            if np.isfinite(slope_per_ns)
            else np.nan
        )

        criterion_last_blocks = last_block_diff_pct <= MAX_LAST_BLOCK_DIFF_PCT
        criterion_cumulative = cumulative_drift_pct <= MAX_CUMULATIVE_DRIFT_PCT
        criterion_slope = normalized_slope <= MAX_NORMALIZED_SLOPE
        converged = bool(
            criterion_last_blocks and criterion_cumulative and criterion_slope
        )

        rows.append(
            {
                "protein_key": protein_key,
                "protein": PROTEINS[protein_key]["label"],
                "temperature_K": temperature,
                "metric": metric,
                "replicate": replicate_number,
                "trajectory_start_ns": float(time_ns.min()),
                "trajectory_end_ns": float(time_ns.max()),
                "duration_ns": duration_ns,
                "overall_mean": overall_mean,
                "overall_sd": overall_sd,
                "penultimate_block_mean": penultimate_mean,
                "final_block_mean": final_mean,
                "last_two_blocks_diff_pct": last_block_diff_pct,
                "cumulative_mean_final20_drift_pct": cumulative_drift_pct,
                "final50_slope_per_ns": slope_per_ns,
                "final50_normalized_slope": normalized_slope,
                "pass_last_two_blocks": criterion_last_blocks,
                "pass_cumulative_mean": criterion_cumulative,
                "pass_final_slope": criterion_slope,
                "converged_all_criteria": converged,
            }
        )

    return pd.DataFrame(rows)


def summarize_condition_convergence(replicate_summary: pd.DataFrame) -> pd.DataFrame:
    """Add a condition-level summary across the three replicates."""
    group_columns = ["protein_key", "protein", "temperature_K", "metric"]

    summary = (
        replicate_summary
        .groupby(group_columns, as_index=False)
        .agg(
            n_replicates=("replicate", "count"),
            n_converged=("converged_all_criteria", "sum"),
            mean_last_two_blocks_diff_pct=("last_two_blocks_diff_pct", "mean"),
            max_last_two_blocks_diff_pct=("last_two_blocks_diff_pct", "max"),
            mean_cumulative_drift_pct=("cumulative_mean_final20_drift_pct", "mean"),
            max_cumulative_drift_pct=("cumulative_mean_final20_drift_pct", "max"),
            mean_final50_normalized_slope=("final50_normalized_slope", "mean"),
            max_final50_normalized_slope=("final50_normalized_slope", "max"),
        )
    )

    summary["all_replicates_converged"] = (
        summary["n_converged"] == summary["n_replicates"]
    )
    summary["convergence_rate_pct"] = (
        100.0 * summary["n_converged"] / summary["n_replicates"]
    )

    return summary


# =========================
# 4. PLOTTING
# =========================

def lighten_color(hex_color: str, amount: float = 0.68) -> tuple:
    """Blend a color with white for individual replicate trajectories."""
    hex_color = hex_color.lstrip("#")
    rgb = np.array(
        [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)],
        dtype=float,
    )
    return tuple(rgb + (1.0 - rgb) * amount)


def apply_axis_style(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", width=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_mean_sd_by_temperature(
    aligned_store: dict,
    temperature: int,
    metric: str,
) -> None:
    """Plot mean ± SD time series for all three proteins at one temperature."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    for protein_key, protein_info in PROTEINS.items():
        aligned = aligned_store[(protein_key, temperature, metric)]
        time_ns = aligned["time_ns"].to_numpy()
        mean = aligned["mean"].to_numpy()
        sd = aligned["sd"].to_numpy()
        color = protein_info["color"]

        if SHOW_INDIVIDUAL_REPLICATES:
            for rep_number in range(1, 4):
                ax.plot(
                    time_ns,
                    aligned[f"rep{rep_number}"],
                    color=lighten_color(color, 0.62),
                    linewidth=0.55,
                    alpha=0.52,
                )

        ax.plot(
            time_ns,
            mean,
            color=color,
            linewidth=1.55,
            label=protein_info["label"],
        )
        ax.fill_between(
            time_ns,
            mean - sd,
            mean + sd,
            color=lighten_color(color, 0.48),
            alpha=0.28,
            linewidth=0,
        )

    ax.set_xlim(left=0)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(METRICS[metric]["ylabel"])
    ax.set_title(f"{metric} trajectories at {temperature} K")
    ax.legend(frameon=False)
    apply_axis_style(ax)
    fig.tight_layout()

    output = FIGURE_DIR / f"{metric}_mean_SD_{temperature}K.{FIGURE_FORMAT}"
    fig.savefig(output, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_block_analysis(
    all_block_stats: pd.DataFrame,
    temperature: int,
    metric: str,
) -> None:
    """Plot replicate-averaged block means ± between-replicate SD."""
    subset = all_block_stats[
        all_block_stats["temperature_K"].eq(temperature)
        & all_block_stats["metric"].eq(metric)
    ].copy()

    fig, ax = plt.subplots(figsize=(7.4, 5.2))

    for protein_key, protein_info in PROTEINS.items():
        current = subset[subset["protein_key"].eq(protein_key)]
        block_summary = (
            current.groupby("block", as_index=False)
            .agg(
                mean=("block_mean", "mean"),
                sd=("block_mean", "std"),
            )
            .sort_values("block")
        )

        x = block_summary["block"].to_numpy()
        y = block_summary["mean"].to_numpy()
        yerr = block_summary["sd"].fillna(0.0).to_numpy()

        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            markersize=5,
            linewidth=1.6,
            capsize=3,
            color=protein_info["color"],
            label=protein_info["label"],
        )

    ax.set_xticks(range(1, N_BLOCKS + 1))
    ax.set_xlabel(f"Trajectory block ({N_BLOCKS} equal-duration blocks)")
    ax.set_ylabel(f"Block mean {METRICS[metric]['ylabel']}")
    ax.set_title(f"{metric} block analysis at {temperature} K")
    ax.legend(frameon=False)
    apply_axis_style(ax)
    fig.tight_layout()

    output = FIGURE_DIR / f"{metric}_block_analysis_{temperature}K.{FIGURE_FORMAT}"
    fig.savefig(output, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_mean(
    aligned_store: dict,
    temperature: int,
    metric: str,
) -> None:
    """Plot the cumulative mean of each replicate."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    for protein_key, protein_info in PROTEINS.items():
        aligned = aligned_store[(protein_key, temperature, metric)]
        time_ns = aligned["time_ns"].to_numpy()
        color = protein_info["color"]

        cumulative_replicates = []

        for rep_number in range(1, 4):
            values = aligned[f"rep{rep_number}"].to_numpy()
            cumulative = np.cumsum(values) / np.arange(1, len(values) + 1)
            cumulative_replicates.append(cumulative)

            ax.plot(
                time_ns,
                cumulative,
                color=color,
                linewidth=0.8,
                alpha=0.35,
            )

        cumulative_matrix = np.vstack(cumulative_replicates)
        cumulative_mean = cumulative_matrix.mean(axis=0)

        ax.plot(
            time_ns,
            cumulative_mean,
            color=color,
            linewidth=2.0,
            label=protein_info["label"],
        )

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(f"Cumulative mean {METRICS[metric]['ylabel']}")
    ax.set_title(f"{metric} cumulative-mean convergence at {temperature} K")
    ax.legend(frameon=False)
    apply_axis_style(ax)
    fig.tight_layout()

    output = FIGURE_DIR / f"{metric}_cumulative_mean_{temperature}K.{FIGURE_FORMAT}"
    fig.savefig(output, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# =========================
# 5. MAIN WORKFLOW
# =========================

def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    aligned_store = {}
    all_block_tables = []
    all_replicate_summaries = []

    for metric in METRICS:
        for temperature in TEMPERATURES:
            for protein_key in PROTEINS:
                print(
                    f"Processing {PROTEINS[protein_key]['label']} | "
                    f"{temperature} K | {metric}"
                )

                replicates = load_replicates(
                    protein_key=protein_key,
                    temperature=temperature,
                    metric=metric,
                )
                aligned = align_replicates(replicates)
                aligned_store[(protein_key, temperature, metric)] = aligned

                aligned_output = (
                    TABLE_DIR
                    / f"{protein_key}_{temperature}K_{metric}_aligned_mean_SD.csv"
                )
                aligned.to_csv(aligned_output, index=False)

                block_stats = calculate_block_statistics(
                    aligned=aligned,
                    protein_key=protein_key,
                    temperature=temperature,
                    metric=metric,
                )
                all_block_tables.append(block_stats)

                block_output = (
                    TABLE_DIR
                    / f"{protein_key}_{temperature}K_{metric}_block_statistics.csv"
                )
                block_stats.to_csv(block_output, index=False)

                replicate_summary = calculate_replicate_convergence(
                    aligned=aligned,
                    block_stats=block_stats,
                    protein_key=protein_key,
                    temperature=temperature,
                    metric=metric,
                )
                all_replicate_summaries.append(replicate_summary)

                summary_output = (
                    TABLE_DIR
                    / f"{protein_key}_{temperature}K_{metric}_convergence_summary.csv"
                )
                replicate_summary.to_csv(summary_output, index=False)

    all_block_stats = pd.concat(all_block_tables, ignore_index=True)
    all_replicate_summary = pd.concat(all_replicate_summaries, ignore_index=True)
    condition_summary = summarize_condition_convergence(all_replicate_summary)

    all_block_stats.to_csv(
        TABLE_DIR / "all_block_statistics.csv",
        index=False,
    )
    all_replicate_summary.to_csv(
        TABLE_DIR / "all_replicate_convergence_summary.csv",
        index=False,
    )
    condition_summary.to_csv(
        TABLE_DIR / "all_condition_convergence_summary.csv",
        index=False,
    )

    for metric in METRICS:
        for temperature in TEMPERATURES:
            plot_mean_sd_by_temperature(
                aligned_store=aligned_store,
                temperature=temperature,
                metric=metric,
            )
            plot_block_analysis(
                all_block_stats=all_block_stats,
                temperature=temperature,
                metric=metric,
            )
            plot_cumulative_mean(
                aligned_store=aligned_store,
                temperature=temperature,
                metric=metric,
            )

    print("\nAnalysis completed.")
    print(f"Tables:  {TABLE_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print("\nCondition-level convergence summary:")
    print(condition_summary.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("once")
    main()
