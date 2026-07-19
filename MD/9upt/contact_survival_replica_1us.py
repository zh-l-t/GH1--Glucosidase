"""
Replicate-level contact survival analysis for 1-us MD trajectories.

Main outputs
------------
1. One survival-probability matrix per replica.
2. Mean and SD survival-probability matrices across three replicas.
3. Stable-contact count for each replica.
4. Mean ± SD stable-contact counts at each temperature.
5. Scatter + mean ± SD plots.
6. CSV summary files suitable for reviewer response.

Important
---------
- This version analyzes each replica separately.
- It analyzes the full trajectory instead of only the first 100 ns.
- Frames are processed directly; trajectory time-step objects are NOT stored.
- Time is sampled by actual trajectory time in ps, avoiding dt-unit mistakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import MDAnalysis as mda
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. USER SETTINGS
# ============================================================

# Change these paths to your real files.
# You can include one or both proteins.
DATASETS = {
    "9UPT": {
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
    },

    # Uncomment and edit these paths after preparing LQBG8 files.
    # "LQBG8": {
    #     300: {
    #         "topology": r"D:/putao/300K LQBG8/300lq1.pdb",
    #         "trajectories": [
    #             r"D:/putao/300K LQBG8/fit1.xtc",
    #             r"D:/putao/300K LQBG8/fit2.xtc",
    #             r"D:/putao/300K LQBG8/fit3.xtc",
    #         ],
    #     },
    #     325: {
    #         "topology": r"D:/putao/325K LQBG8/325lq1.pdb",
    #         "trajectories": [
    #             r"D:/putao/325K LQBG8/fit1.xtc",
    #             r"D:/putao/325K LQBG8/fit2.xtc",
    #             r"D:/putao/325K LQBG8/fit3.xtc",
    #         ],
    #     },
    #     350: {
    #         "topology": r"D:/putao/350K LQBG8/350lq1.pdb",
    #         "trajectories": [
    #             r"D:/putao/350K LQBG8/fit1.xtc",
    #             r"D:/putao/350K LQBG8/fit2.xtc",
    #             r"D:/putao/350K LQBG8/fit3.xtc",
    #         ],
    #     },
    # },
}

OUTPUT_DIR = Path(r"D:/GH1/trj/9upt/contact_replica_statistics")

# Contact definition
DISTANCE_THRESHOLD_ANGSTROM = 8.0

# Stable contact definition:
# a residue pair is considered stable when it is present in at least 50% of sampled frames
SURVIVAL_THRESHOLD = 0.5

# Analyze the full 1-us trajectory, sampling every 0.5 ns.
# For a 1000-ns trajectory, this gives about 2001 sampled frames including time zero.
SNAPSHOT_INTERVAL_NS = 0.5

# Set to None to analyze the entire trajectory.
# If you want only the equilibrated part, for example 200-1000 ns:
ANALYSIS_START_NS = 0.0
ANALYSIS_END_NS = None

# Exclude trivial sequence-neighbor contacts.
# 0 means keep all i<j contacts.
# 3 means exclude |i-j| <= 3, which is often useful for long-range contacts.
MIN_SEQUENCE_SEPARATION = 0

# Residue range used in the original script:
# from the first beta-strand start to the last beta-strand end.
# Note: this is a continuous range and therefore includes intervening helices and loops.
ANALYSIS_RESID_START = 11
ANALYSIS_RESID_END = 397

# Structural annotations for plotting
BETA_RANGES = {
   'β1': (11, 15),
    'β2': (75, 79),
    'β3': (113, 118),
    'β4': (160, 162),
    'β5': (216, 222),
    'β6': (291, 294),
    'β7': (351, 353),
    'β8': (398, 401)
}

ALPHA_RANGES = {
     'α1': (57, 71),
    'α2': (95, 111),
    'α3': (137, 157),
    'α4': (187, 211),
    'α5': (233, 255),
    'α6': (332, 345),
    'α7': (373, 392),
    'α8': (434, 445)
}


# ============================================================
# 2. DATA STRUCTURES
# ============================================================

@dataclass
class ReplicaResult:
    protein: str
    temperature: int
    replica: int
    trajectory: str
    n_selected_residues: int
    n_sampled_frames: int
    first_sampled_time_ns: float
    last_sampled_time_ns: float
    stable_contact_count: int
    mean_survival_probability_all_pairs: float
    mean_survival_probability_detected_pairs: float
    survival_matrix: np.ndarray
    residue_ids: np.ndarray


# ============================================================
# 3. CORE FUNCTIONS
# ============================================================

def validate_files(topology: str, trajectories: List[str]) -> None:
    missing = []
    if not Path(topology).exists():
        missing.append(topology)
    for trajectory in trajectories:
        if not Path(trajectory).exists():
            missing.append(trajectory)

    if missing:
        message = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"These files were not found:\n{message}")


def build_residue_selection(start_resid: int, end_resid: int) -> str:
    return f"name CA and resid {start_resid}:{end_resid}"


def calculate_contact_mask(
    coordinates: np.ndarray,
    threshold_angstrom: float,
    min_sequence_separation: int,
) -> np.ndarray:
    """
    Return an upper-triangular boolean contact matrix for one frame.
    """
    displacement = coordinates[:, None, :] - coordinates[None, :, :]
    distance_matrix = np.sqrt(np.sum(displacement * displacement, axis=2))

    contact_mask = distance_matrix < threshold_angstrom

    # Keep only i < j
    contact_mask = np.triu(contact_mask, k=1)

    # Optionally remove near-neighbor contacts
    if min_sequence_separation > 0:
        n = contact_mask.shape[0]
        row_idx, col_idx = np.indices((n, n))
        contact_mask &= (col_idx - row_idx) > min_sequence_separation

    return contact_mask


def iter_sampled_frames(
    universe: mda.Universe,
    interval_ns: float,
    start_ns: float,
    end_ns: float | None,
):
    """
    Yield trajectory frames based on actual trajectory time.

    MDAnalysis trajectory time is normally in ps.
    """
    interval_ps = interval_ns * 1000.0
    start_ps = start_ns * 1000.0
    end_ps = None if end_ns is None else end_ns * 1000.0

    next_sample_ps = start_ps
    tolerance_ps = max(1e-6, interval_ps * 1e-6)

    for ts in universe.trajectory:
        time_ps = float(ts.time)

        if time_ps + tolerance_ps < start_ps:
            continue

        if end_ps is not None and time_ps - tolerance_ps > end_ps:
            break

        if time_ps + tolerance_ps >= next_sample_ps:
            yield ts
            next_sample_ps += interval_ps


def analyze_single_replica(
    protein: str,
    temperature: int,
    replica_index: int,
    topology: str,
    trajectory: str,
) -> ReplicaResult:
    print(
        f"\n[{protein} | {temperature} K | replica {replica_index}] "
        f"Loading {trajectory}"
    )

    universe = mda.Universe(topology, trajectory)
    selection_string = build_residue_selection(
        ANALYSIS_RESID_START,
        ANALYSIS_RESID_END,
    )
    selected_ca = universe.select_atoms(selection_string)

    if len(selected_ca) == 0:
        raise ValueError(
            f"No CA atoms selected with: {selection_string}\n"
            f"Check residue numbering in {topology}."
        )

    residue_ids = selected_ca.resids.copy()
    n_residues = len(selected_ca)
    contact_counts = np.zeros((n_residues, n_residues), dtype=np.uint32)

    sampled_times_ns: List[float] = []

    for ts in iter_sampled_frames(
        universe=universe,
        interval_ns=SNAPSHOT_INTERVAL_NS,
        start_ns=ANALYSIS_START_NS,
        end_ns=ANALYSIS_END_NS,
    ):
        coordinates = selected_ca.positions.copy()

        frame_contacts = calculate_contact_mask(
            coordinates=coordinates,
            threshold_angstrom=DISTANCE_THRESHOLD_ANGSTROM,
            min_sequence_separation=MIN_SEQUENCE_SEPARATION,
        )

        contact_counts += frame_contacts.astype(np.uint32)
        sampled_times_ns.append(float(ts.time) / 1000.0)

    n_frames = len(sampled_times_ns)

    if n_frames == 0:
        raise RuntimeError(
            f"No frames were sampled from {trajectory}. "
            "Check trajectory times and analysis window."
        )

    upper_survival = contact_counts.astype(float) / float(n_frames)

    # Symmetric matrix for plotting
    survival_matrix = upper_survival + upper_survival.T

    upper_mask = np.triu(
        np.ones_like(upper_survival, dtype=bool),
        k=1,
    )

    if MIN_SEQUENCE_SEPARATION > 0:
        row_idx, col_idx = np.indices(upper_survival.shape)
        upper_mask &= (col_idx - row_idx) > MIN_SEQUENCE_SEPARATION

    stable_contact_count = int(
        np.sum(
            (upper_survival >= SURVIVAL_THRESHOLD)
            & upper_mask
        )
    )

    all_pair_values = upper_survival[upper_mask]
    detected_pair_values = all_pair_values[all_pair_values > 0]

    mean_all_pairs = float(np.mean(all_pair_values))
    mean_detected_pairs = (
        float(np.mean(detected_pair_values))
        if detected_pair_values.size > 0
        else 0.0
    )

    result = ReplicaResult(
        protein=protein,
        temperature=temperature,
        replica=replica_index,
        trajectory=trajectory,
        n_selected_residues=n_residues,
        n_sampled_frames=n_frames,
        first_sampled_time_ns=sampled_times_ns[0],
        last_sampled_time_ns=sampled_times_ns[-1],
        stable_contact_count=stable_contact_count,
        mean_survival_probability_all_pairs=mean_all_pairs,
        mean_survival_probability_detected_pairs=mean_detected_pairs,
        survival_matrix=survival_matrix,
        residue_ids=residue_ids,
    )

    print(
        f"  Selected CA atoms: {n_residues}\n"
        f"  Sampled frames: {n_frames}\n"
        f"  Sampled time: {sampled_times_ns[0]:.3f}–"
        f"{sampled_times_ns[-1]:.3f} ns\n"
        f"  Stable contacts (P >= {SURVIVAL_THRESHOLD}): "
        f"{stable_contact_count}"
    )

    return result


# ============================================================
# 4. PLOTTING FUNCTIONS
# ============================================================

def structural_ticks(residue_ids: np.ndarray) -> Tuple[List[float], List[str]]:
    residue_to_index = {int(resid): idx for idx, resid in enumerate(residue_ids)}

    ticks: List[Tuple[float, str]] = []

    for label, (start, end) in list(BETA_RANGES.items()) + list(ALPHA_RANGES.items()):
        valid_indices = [
            residue_to_index[resid]
            for resid in range(start, end + 1)
            if resid in residue_to_index
        ]
        if valid_indices:
            ticks.append((float(np.mean(valid_indices)), label))

    ticks.sort(key=lambda item: item[0])
    return [item[0] for item in ticks], [item[1] for item in ticks]


def plot_survival_matrix(
    matrix: np.ndarray,
    residue_ids: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    ticks, labels = structural_ticks(residue_ids)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    image = ax.imshow(
        matrix,
        origin="lower",
        cmap="Reds",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        aspect="equal",
    )

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Structural module")
    ax.set_ylabel("Structural module")
    ax.set_title(title)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Contact survival probability")

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_mean_sd_survival_matrix(
    mean_matrix: np.ndarray,
    sd_matrix: np.ndarray,
    residue_ids: np.ndarray,
    protein: str,
    temperature: int,
    output_dir: Path,
) -> None:
    plot_survival_matrix(
        matrix=mean_matrix,
        residue_ids=residue_ids,
        title=f"{protein}, {temperature} K: mean contact survival",
        output_path=output_dir
        / f"{protein}_{temperature}K_contact_survival_mean.png",
    )

    ticks, labels = structural_ticks(residue_ids)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    image = ax.imshow(
        sd_matrix,
        origin="lower",
        cmap="Greys",
        vmin=0.0,
        vmax=max(float(np.max(sd_matrix)), 1e-8),
        interpolation="nearest",
        aspect="equal",
    )

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Structural module")
    ax.set_ylabel("Structural module")
    ax.set_title(
        f"{protein}, {temperature} K: SD across replicas"
    )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("SD of contact survival probability")

    fig.tight_layout()
    fig.savefig(
        output_dir
        / f"{protein}_{temperature}K_contact_survival_SD.png",
        dpi=600,
    )
    plt.close(fig)


def plot_stable_contacts_by_temperature(
    summary_df: pd.DataFrame,
    protein: str,
    output_path: Path,
) -> None:
    protein_df = summary_df[summary_df["protein"] == protein].copy()
    temperatures = sorted(protein_df["temperature"].unique())

    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    for x_position, temperature in enumerate(temperatures):
        values = (
            protein_df.loc[
                protein_df["temperature"] == temperature,
                "stable_contact_count",
            ]
            .astype(float)
            .to_numpy()
        )

        # Small deterministic horizontal offsets so the three points are visible.
        offsets = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(
            np.full(len(values), x_position) + offsets,
            values,
            s=45,
            zorder=3,
            label=None,
        )

        mean_value = float(np.mean(values))
        sd_value = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        ax.errorbar(
            x_position,
            mean_value,
            yerr=sd_value,
            fmt="o",
            capsize=5,
            linewidth=1.5,
            markersize=6,
            zorder=4,
        )

    ax.set_xticks(range(len(temperatures)))
    ax.set_xticklabels([f"{temp} K" for temp in temperatures])
    ax.set_xlabel("Temperature")
    ax.set_ylabel(
        f"Stable contact count\n"
        f"(survival probability ≥ {SURVIVAL_THRESHOLD})"
    )
    ax.set_title(protein)
    ax.tick_params(direction="out")

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def plot_mean_survival_by_temperature(
    summary_df: pd.DataFrame,
    protein: str,
    output_path: Path,
) -> None:
    protein_df = summary_df[summary_df["protein"] == protein].copy()
    temperatures = sorted(protein_df["temperature"].unique())

    fig, ax = plt.subplots(figsize=(6.5, 5.2))

    column = "mean_survival_probability_detected_pairs"

    for x_position, temperature in enumerate(temperatures):
        values = (
            protein_df.loc[
                protein_df["temperature"] == temperature,
                column,
            ]
            .astype(float)
            .to_numpy()
        )

        offsets = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(
            np.full(len(values), x_position) + offsets,
            values,
            s=45,
            zorder=3,
        )

        mean_value = float(np.mean(values))
        sd_value = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        ax.errorbar(
            x_position,
            mean_value,
            yerr=sd_value,
            fmt="o",
            capsize=5,
            linewidth=1.5,
            markersize=6,
            zorder=4,
        )

    ax.set_xticks(range(len(temperatures)))
    ax.set_xticklabels([f"{temp} K" for temp in temperatures])
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Mean contact survival probability")
    ax.set_title(f"{protein}: detected residue pairs")
    ax.tick_params(direction="out")

    fig.tight_layout()
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


# ============================================================
# 5. OUTPUT TABLES
# ============================================================

def replica_results_to_dataframe(results: List[ReplicaResult]) -> pd.DataFrame:
    rows = []

    for result in results:
        rows.append(
            {
                "protein": result.protein,
                "temperature": result.temperature,
                "replica": result.replica,
                "trajectory": result.trajectory,
                "n_selected_residues": result.n_selected_residues,
                "n_sampled_frames": result.n_sampled_frames,
                "first_sampled_time_ns": result.first_sampled_time_ns,
                "last_sampled_time_ns": result.last_sampled_time_ns,
                "stable_contact_count": result.stable_contact_count,
                "mean_survival_probability_all_pairs":
                    result.mean_survival_probability_all_pairs,
                "mean_survival_probability_detected_pairs":
                    result.mean_survival_probability_detected_pairs,
            }
        )

    return pd.DataFrame(rows)


def make_group_summary(replica_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        replica_df
        .groupby(["protein", "temperature"], as_index=False)
        .agg(
            n_replicas=("replica", "count"),
            stable_contacts_mean=("stable_contact_count", "mean"),
            stable_contacts_sd=("stable_contact_count", "std"),
            stable_contacts_min=("stable_contact_count", "min"),
            stable_contacts_max=("stable_contact_count", "max"),
            mean_survival_detected_pairs_mean=(
                "mean_survival_probability_detected_pairs",
                "mean",
            ),
            mean_survival_detected_pairs_sd=(
                "mean_survival_probability_detected_pairs",
                "std",
            ),
        )
    )

    return grouped


# ============================================================
# 6. MAIN WORKFLOW
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results: List[ReplicaResult] = []

    for protein, temperature_data in DATASETS.items():
        protein_output_dir = OUTPUT_DIR / protein
        protein_output_dir.mkdir(parents=True, exist_ok=True)

        for temperature, data in sorted(temperature_data.items()):
            topology = data["topology"]
            trajectories = data["trajectories"]

            validate_files(topology, trajectories)

            temperature_results: List[ReplicaResult] = []

            for replica_index, trajectory in enumerate(trajectories, start=1):
                result = analyze_single_replica(
                    protein=protein,
                    temperature=temperature,
                    replica_index=replica_index,
                    topology=topology,
                    trajectory=trajectory,
                )

                temperature_results.append(result)
                all_results.append(result)

                np.save(
                    protein_output_dir
                    / (
                        f"{protein}_{temperature}K_rep{replica_index}_"
                        "survival_matrix.npy"
                    ),
                    result.survival_matrix,
                )

                plot_survival_matrix(
                    matrix=result.survival_matrix,
                    residue_ids=result.residue_ids,
                    title=(
                        f"{protein}, {temperature} K, "
                        f"replica {replica_index}"
                    ),
                    output_path=protein_output_dir
                    / (
                        f"{protein}_{temperature}K_rep{replica_index}_"
                        "survival_map.png"
                    ),
                )

            matrices = np.stack(
                [result.survival_matrix for result in temperature_results],
                axis=0,
            )

            mean_matrix = np.mean(matrices, axis=0)
            sd_matrix = np.std(matrices, axis=0, ddof=1)

            np.save(
                protein_output_dir
                / f"{protein}_{temperature}K_survival_mean.npy",
                mean_matrix,
            )
            np.save(
                protein_output_dir
                / f"{protein}_{temperature}K_survival_SD.npy",
                sd_matrix,
            )

            plot_mean_sd_survival_matrix(
                mean_matrix=mean_matrix,
                sd_matrix=sd_matrix,
                residue_ids=temperature_results[0].residue_ids,
                protein=protein,
                temperature=temperature,
                output_dir=protein_output_dir,
            )

    replica_df = replica_results_to_dataframe(all_results)
    replica_df.to_csv(
        OUTPUT_DIR / "contact_statistics_by_replica.csv",
        index=False,
    )

    group_summary_df = make_group_summary(replica_df)
    group_summary_df.to_csv(
        OUTPUT_DIR / "contact_statistics_mean_SD.csv",
        index=False,
    )

    for protein in DATASETS:
        plot_stable_contacts_by_temperature(
            summary_df=replica_df,
            protein=protein,
            output_path=OUTPUT_DIR
            / f"{protein}_stable_contacts_mean_SD.png",
        )

        plot_mean_survival_by_temperature(
            summary_df=replica_df,
            protein=protein,
            output_path=OUTPUT_DIR
            / f"{protein}_mean_contact_survival_mean_SD.png",
        )

    print("\nAnalysis completed.")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("\nMain reviewer-facing files:")
    print("  contact_statistics_by_replica.csv")
    print("  contact_statistics_mean_SD.csv")
    for protein in DATASETS:
        print(f"  {protein}_stable_contacts_mean_SD.png")
        print(f"  {protein}_mean_contact_survival_mean_SD.png")


if __name__ == "__main__":
    main()
