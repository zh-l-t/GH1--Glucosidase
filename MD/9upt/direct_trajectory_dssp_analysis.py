#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Direct secondary-structure analysis from GROMACS TPR + XTC/TRR trajectories.

This script bypasses `gmx dssp` and uses MDAnalysis.analysis.dssp directly.
It generates, for each temperature and across independent replicas:

1. Replica-averaged secondary-structure timeline
2. Per-residue occupancy heatmap
3. Per-residue occupancy difference map relative to a reference temperature
4. Secondary-structure transition matrix
5. Global secondary-structure fraction versus time
6. Mean global fractions with replica SD
7. CSV files with all numerical results

MDAnalysis DSSP uses three states:
    H = helix
    E = beta sheet
    - = loop/unordered

Required packages:
    pip install "MDAnalysis>=2.9" numpy pandas matplotlib

Recommended directory layout:
D:/GH1/trj/bsm/
├── 300/
│   ├── md1.tpr
│   ├── md1.xtc
│   ├── md2.tpr
│   ├── md2.xtc
│   ├── md3.tpr
│   └── md3.xtc
├── 325/
│   └── ...
└── 350/
    └── ...

Edit the CONFIGURATION section below before running.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import MDAnalysis as mda
from MDAnalysis.analysis.dssp import DSSP


# ============================================================
# CONFIGURATION: EDIT THIS SECTION
# ============================================================

ROOT = Path(r"D:\GH1\trj\9upt")

# Each temperature contains three independent replicas.
# Change filenames to match your actual files.
SYSTEMS: Dict[str, List[Tuple[str, str]]] = {
    "300": [
        ("protein.pdb", "fit1.xtc"),
        ("protein.pdb", "fit2.xtc"),
        ("protein.pdb", "fit3.xtc"),
    ],
    "325": [
        ("protein.pdb", "fit1.xtc"),
        ("protein.pdb", "fit2.xtc"),
        ("protein.pdb", "fit3.xtc"),
    ],
    "350": [
        ("protein.pdb", "fit1.xtc"),
        ("protein.pdb", "fit2.xtc"),
        ("protein.pdb", "fit3.xtc"),
    ],
}

REFERENCE_TEMPERATURE = "300"

# Analyze the equilibrated interval only.
EQUIL_START_NS = 500.0
EQUIL_END_NS = 1000.0

# Analyze every Nth saved frame.
# Example: if XTC is saved every 100 ps, STRIDE=10 means one frame per 1 ns.
# For an initial test, use 10 or 20 to reduce runtime.
STRIDE = 10

# Transition lag in analyzed frames.
# Physical lag = trajectory frame interval × STRIDE × TRANSITION_LAG
TRANSITION_LAG = 1

# Number of CPU workers.
# On Windows, serial is safest. Set BACKEND="multiprocessing" and N_WORKERS=4
# only after confirming the serial run works.
BACKEND = "serial"
N_WORKERS = 1

OUTPUT_DIR = ROOT / "direct_dssp_analysis"
DPI = 600
RESIDUE_TICK_STEP = 25

# Timeline figures can become very large. Limit displayed frames by sampling.
MAX_TIMELINE_COLUMNS = 1200


# ============================================================
# CONSTANTS
# ============================================================

STATE_ORDER = ["Loop", "Helix", "Sheet"]
STATE_CHARS = np.array(["-", "H", "E"])
CHAR_TO_INDEX = {"-": 0, "H": 1, "E": 2}


def get_frame_indices(
    universe: mda.Universe,
    start_ns: float,
    end_ns: float,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return trajectory frame indices and corresponding times in ns."""
    if stride < 1:
        raise ValueError("STRIDE must be >= 1.")
    if end_ns <= start_ns:
        raise ValueError("EQUIL_END_NS must be greater than EQUIL_START_NS.")

    selected_frames = []
    selected_times = []

    for ts in universe.trajectory:
        time_ns = float(ts.time) / 1000.0  # GROMACS time is normally ps
        if start_ns <= time_ns <= end_ns:
            selected_frames.append(ts.frame)
            selected_times.append(time_ns)

    if not selected_frames:
        available_start = float(universe.trajectory[0].time) / 1000.0
        available_end = float(universe.trajectory[-1].time) / 1000.0
        raise ValueError(
            f"No frames found in {start_ns}-{end_ns} ns. "
            f"Trajectory covers approximately {available_start}-{available_end} ns."
        )

    selected_frames = np.asarray(selected_frames, dtype=int)[::stride]
    selected_times = np.asarray(selected_times, dtype=float)[::stride]

    if len(selected_frames) < 2:
        raise ValueError("Fewer than two analyzed frames remain after applying STRIDE.")

    return selected_frames, selected_times


def run_dssp(
    tpr_path: Path,
    traj_path: Path,
    start_ns: float,
    end_ns: float,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run MDAnalysis DSSP.

    Returns
    -------
    assignments : (n_frames, n_residues), chars '-', 'H', 'E'
    resids      : (n_residues,)
    times_ns    : (n_frames,)
    """
    if not tpr_path.exists():
        raise FileNotFoundError(f"Missing topology: {tpr_path}")
    if not traj_path.exists():
        raise FileNotFoundError(f"Missing trajectory: {traj_path}")

    print(f"\nLoading:\n  {tpr_path}\n  {traj_path}")
    u = mda.Universe(str(tpr_path), str(traj_path))

    protein = u.select_atoms("protein")
    if protein.n_atoms == 0:
        raise ValueError(
            f"No atoms matched the MDAnalysis selection 'protein' in {tpr_path}"
        )

    frames, times_ns = get_frame_indices(
        u, start_ns=start_ns, end_ns=end_ns, stride=stride
    )

    print(
        f"Protein atoms: {protein.n_atoms}; protein residues: {protein.n_residues}; "
        f"analyzed frames: {len(frames)}"
    )

    analysis = DSSP(protein, guess_hydrogens=True)

    run_kwargs = dict(frames=frames, verbose=True, backend=BACKEND)
    if BACKEND != "serial":
        run_kwargs["n_workers"] = N_WORKERS

    result = analysis.run(**run_kwargs)

    assignments = np.asarray(result.results.dssp)
    resids = np.asarray(result.results.resids)

    if assignments.shape[0] != len(times_ns):
        raise RuntimeError(
            "DSSP output frame count does not match selected trajectory times."
        )

    unique, counts = np.unique(assignments, return_counts=True)
    count_text = ", ".join(f"{u}:{c}" for u, c in zip(unique, counts))
    print(f"DSSP states found: {count_text}")

    return assignments, resids, times_ns


def assignments_to_onehot(assignments: np.ndarray) -> np.ndarray:
    """Convert DSSP chars to one-hot array: Loop, Helix, Sheet."""
    onehot = np.zeros((*assignments.shape, 3), dtype=np.float32)
    for idx, char in enumerate(STATE_CHARS):
        onehot[:, :, idx] = assignments == char
    return onehot


def per_residue_occupancy(assignments: np.ndarray) -> np.ndarray:
    """Return occupancy, shape (3 states, n_residues)."""
    onehot = assignments_to_onehot(assignments)
    return onehot.mean(axis=0).T


def global_fraction(assignments: np.ndarray) -> np.ndarray:
    """Return global fraction per frame, shape (n_frames, 3 states)."""
    onehot = assignments_to_onehot(assignments)
    return onehot.mean(axis=1)


def transition_counts(assignments: np.ndarray, lag: int) -> np.ndarray:
    """
    Count pooled residue-wise transitions between analyzed frames.

    Rows are initial states and columns are final states.
    """
    if lag < 1:
        raise ValueError("TRANSITION_LAG must be >= 1.")
    if assignments.shape[0] <= lag:
        raise ValueError("Not enough frames for the requested transition lag.")

    initial = assignments[:-lag].reshape(-1)
    final = assignments[lag:].reshape(-1)

    counts = np.zeros((3, 3), dtype=np.int64)
    for i, char_i in enumerate(STATE_CHARS):
        mask = initial == char_i
        for j, char_j in enumerate(STATE_CHARS):
            counts[i, j] = np.count_nonzero(mask & (final == char_j))
    return counts


def row_normalize(counts: np.ndarray) -> np.ndarray:
    row_sum = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts,
        row_sum,
        out=np.zeros_like(counts, dtype=float),
        where=row_sum != 0,
    )


def save_matrix_csv(matrix: np.ndarray, path: Path):
    df = pd.DataFrame(matrix, index=STATE_ORDER, columns=STATE_ORDER)
    df.index.name = "Initial_state"
    df.to_csv(path, float_format="%.8f")


def make_residue_ticks(ax, resids: np.ndarray, step: int):
    positions = np.arange(0, len(resids), step)
    ax.set_xticks(positions)
    ax.set_xticklabels(resids[positions])


def plot_transition_matrix(
    probability: np.ndarray,
    temperature: str,
    path: Path,
):
    fig, ax = plt.subplots(figsize=(5.7, 4.8))
    image = ax.imshow(probability, vmin=0, vmax=1, aspect="equal")

    ax.set_xticks(range(3))
    ax.set_xticklabels(STATE_ORDER)
    ax.set_yticks(range(3))
    ax.set_yticklabels(STATE_ORDER)
    ax.set_xlabel("Final secondary structure")
    ax.set_ylabel("Initial secondary structure")
    ax.set_title(f"{temperature} K")

    for i in range(3):
        for j in range(3):
            value = probability[i, j]
            ax.text(
                j, i, f"{value:.3f}",
                ha="center", va="center",
                color="white" if value > 0.55 else "black",
            )

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Transition probability")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_occupancy_heatmap(
    occupancy: np.ndarray,
    resids: np.ndarray,
    temperature: str,
    path: Path,
):
    fig_width = max(10, len(resids) / 30)
    fig, ax = plt.subplots(figsize=(fig_width, 3.8))

    image = ax.imshow(
        occupancy,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(range(3))
    ax.set_yticklabels(STATE_ORDER)
    make_residue_ticks(ax, resids, RESIDUE_TICK_STEP)
    ax.set_xlabel("Residue")
    ax.set_ylabel("Secondary structure")
    ax.set_title(f"{temperature} K: mean occupancy across replicas")

    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Occupancy")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_difference_heatmap(
    difference: np.ndarray,
    resids: np.ndarray,
    temperature: str,
    reference: str,
    path: Path,
):
    limit = float(np.max(np.abs(difference)))
    if limit == 0:
        limit = 1

    fig_width = max(10, len(resids) / 30)
    fig, ax = plt.subplots(figsize=(fig_width, 3.8))

    image = ax.imshow(
        difference,
        aspect="auto",
        interpolation="nearest",
        vmin=-limit,
        vmax=limit,
        cmap="coolwarm",
    )
    ax.set_yticks(range(3))
    ax.set_yticklabels(STATE_ORDER)
    make_residue_ticks(ax, resids, RESIDUE_TICK_STEP)
    ax.set_xlabel("Residue")
    ax.set_ylabel("Secondary structure")
    ax.set_title(f"{temperature} K − {reference} K")

    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Δ occupancy")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(
    assignments: np.ndarray,
    resids: np.ndarray,
    times_ns: np.ndarray,
    temperature: str,
    replica_number: int,
    path: Path,
):
    """
    Plot frame × residue assignments as a secondary-structure timeline.
    Numeric states: loop=0, helix=1, sheet=2.
    """
    frame_step = max(1, int(np.ceil(assignments.shape[0] / MAX_TIMELINE_COLUMNS)))
    display = assignments[::frame_step]
    display_times = times_ns[::frame_step]

    numeric = np.vectorize(CHAR_TO_INDEX.get)(display)

    fig_width = max(11, len(resids) / 35)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))

    image = ax.imshow(
        numeric.T,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        vmin=0,
        vmax=2,
    )

    make_residue_ticks(ax, resids, RESIDUE_TICK_STEP)
    ax.set_xlabel("Analyzed frame")
    ax.set_ylabel("Residue")
    ax.set_title(f"{temperature} K, replica {replica_number}: secondary structure")

    n_time_ticks = min(8, len(display_times))
    positions = np.linspace(0, len(display_times) - 1, n_time_ticks, dtype=int)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{display_times[i]:.0f}" for i in positions])
    ax.set_xlabel("Time (ns)")

    cbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(STATE_ORDER)
    cbar.set_label("Secondary structure")

    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_global_fraction_time(
    fractions: np.ndarray,
    times_ns: np.ndarray,
    temperature: str,
    replica_number: int,
    path: Path,
):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for idx, state in enumerate(STATE_ORDER):
        ax.plot(times_ns, fractions[:, idx], linewidth=1.0, label=state)

    ax.set_ylim(0, 1)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Fraction of protein residues")
    ax.set_title(f"{temperature} K, replica {replica_number}")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_global_fraction_summary(
    temperatures: List[str],
    global_replica_means: Dict[str, np.ndarray],
    path: Path,
):
    """
    Grouped bars of whole-protein average fractions.
    Error bars are SD among replicas.
    """
    x = np.arange(len(temperatures))
    width = 0.23

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for state_idx, state in enumerate(STATE_ORDER):
        values = np.array([
            global_replica_means[temp][:, state_idx].mean()
            for temp in temperatures
        ])
        errors = np.array([
            global_replica_means[temp][:, state_idx].std(ddof=1)
            if global_replica_means[temp].shape[0] > 1 else 0.0
            for temp in temperatures
        ])
        ax.bar(
            x + (state_idx - 1) * width,
            values,
            width,
            yerr=errors,
            capsize=3,
            label=state,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t} K" for t in temperatures])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean fraction of protein residues")
    ax.set_title("Global secondary-structure fractions: replica mean ± SD")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def export_residue_occupancy_long(
    temperatures: List[str],
    replica_occupancies: Dict[str, List[np.ndarray]],
    resids: np.ndarray,
    path: Path,
):
    rows = []
    for temp in temperatures:
        for rep_idx, occupancy in enumerate(replica_occupancies[temp], start=1):
            for state_idx, state in enumerate(STATE_ORDER):
                for residue_idx, resid in enumerate(resids):
                    rows.append({
                        "temperature_K": temp,
                        "replica": rep_idx,
                        "resid": int(resid),
                        "secondary_structure": state,
                        "occupancy": float(occupancy[state_idx, residue_idx]),
                    })
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8f")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temperatures = list(SYSTEMS.keys())
    if REFERENCE_TEMPERATURE not in temperatures:
        raise ValueError(
            f"REFERENCE_TEMPERATURE={REFERENCE_TEMPERATURE} is not in SYSTEMS."
        )

    replica_occupancies: Dict[str, List[np.ndarray]] = {}
    replica_global_means: Dict[str, np.ndarray] = {}
    mean_occupancies: Dict[str, np.ndarray] = {}
    sd_occupancies: Dict[str, np.ndarray] = {}
    transition_probabilities: Dict[str, np.ndarray] = {}
    transition_counts_all: Dict[str, np.ndarray] = {}

    common_resids = None
    summary_rows = []

    print("=" * 76)
    print("Direct trajectory DSSP analysis with MDAnalysis")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Interval: {EQUIL_START_NS}-{EQUIL_END_NS} ns")
    print(f"Stride: {STRIDE}")
    print("=" * 76)

    for temperature, replicas in SYSTEMS.items():
        replica_occupancies[temperature] = []
        replica_global_mean_rows = []
        pooled_transition_counts = np.zeros((3, 3), dtype=np.int64)

        for replica_index, (tpr_name, traj_name) in enumerate(replicas, start=1):
            tpr_path = ROOT / temperature / tpr_name
            traj_path = ROOT / temperature / traj_name

            assignments, resids, times_ns = run_dssp(
                tpr_path=tpr_path,
                traj_path=traj_path,
                start_ns=EQUIL_START_NS,
                end_ns=EQUIL_END_NS,
                stride=STRIDE,
            )

            if common_resids is None:
                common_resids = resids.copy()
            elif not np.array_equal(resids, common_resids):
                raise ValueError(
                    f"Residue IDs differ in {temperature} K replica {replica_index}."
                )

            occupancy = per_residue_occupancy(assignments)
            fractions = global_fraction(assignments)
            counts = transition_counts(assignments, TRANSITION_LAG)

            replica_occupancies[temperature].append(occupancy)
            replica_global_mean_rows.append(fractions.mean(axis=0))
            pooled_transition_counts += counts

            np.save(
                OUTPUT_DIR / f"dssp_assignments_{temperature}K_rep{replica_index}.npy",
                assignments,
            )

            pd.DataFrame(
                assignments,
                index=times_ns,
                columns=resids,
            ).to_csv(
                OUTPUT_DIR / f"dssp_assignments_{temperature}K_rep{replica_index}.csv"
            )

            plot_timeline(
                assignments,
                resids,
                times_ns,
                temperature,
                replica_index,
                OUTPUT_DIR / f"timeline_{temperature}K_rep{replica_index}.png",
            )

            plot_global_fraction_time(
                fractions,
                times_ns,
                temperature,
                replica_index,
                OUTPUT_DIR / f"global_fraction_time_{temperature}K_rep{replica_index}.png",
            )

            physical_lag_ns = (
                float(np.median(np.diff(times_ns))) * TRANSITION_LAG
                if len(times_ns) > 1 else np.nan
            )

            summary_rows.append({
                "temperature_K": temperature,
                "replica": replica_index,
                "tpr": str(tpr_path),
                "trajectory": str(traj_path),
                "analyzed_frames": assignments.shape[0],
                "protein_residues": assignments.shape[1],
                "start_time_ns": float(times_ns[0]),
                "end_time_ns": float(times_ns[-1]),
                "median_analyzed_frame_interval_ns": float(np.median(np.diff(times_ns))),
                "transition_lag_ns": physical_lag_ns,
                "mean_loop_fraction": float(fractions[:, 0].mean()),
                "mean_helix_fraction": float(fractions[:, 1].mean()),
                "mean_sheet_fraction": float(fractions[:, 2].mean()),
            })

        occupancy_stack = np.stack(replica_occupancies[temperature], axis=0)
        mean_occupancies[temperature] = occupancy_stack.mean(axis=0)
        sd_occupancies[temperature] = occupancy_stack.std(axis=0, ddof=1)

        replica_global_means[temperature] = np.vstack(replica_global_mean_rows)
        transition_counts_all[temperature] = pooled_transition_counts
        transition_probabilities[temperature] = row_normalize(
            pooled_transition_counts
        )

        save_matrix_csv(
            pooled_transition_counts,
            OUTPUT_DIR / f"transition_counts_{temperature}K.csv",
        )
        save_matrix_csv(
            transition_probabilities[temperature],
            OUTPUT_DIR / f"transition_probability_{temperature}K.csv",
        )

        plot_transition_matrix(
            transition_probabilities[temperature],
            temperature,
            OUTPUT_DIR / f"transition_matrix_{temperature}K.png",
        )

        plot_occupancy_heatmap(
            mean_occupancies[temperature],
            common_resids,
            temperature,
            OUTPUT_DIR / f"occupancy_heatmap_{temperature}K.png",
        )

    assert common_resids is not None

    reference_occupancy = mean_occupancies[REFERENCE_TEMPERATURE]

    for temperature in temperatures:
        if temperature == REFERENCE_TEMPERATURE:
            continue
        difference = mean_occupancies[temperature] - reference_occupancy

        plot_difference_heatmap(
            difference,
            common_resids,
            temperature,
            REFERENCE_TEMPERATURE,
            OUTPUT_DIR
            / f"occupancy_difference_{temperature}K_minus_{REFERENCE_TEMPERATURE}K.png",
        )

        rows = []
        for state_idx, state in enumerate(STATE_ORDER):
            for residue_idx, resid in enumerate(common_resids):
                rows.append({
                    "temperature_K": temperature,
                    "reference_temperature_K": REFERENCE_TEMPERATURE,
                    "resid": int(resid),
                    "secondary_structure": state,
                    "occupancy_difference": float(
                        difference[state_idx, residue_idx]
                    ),
                })
        pd.DataFrame(rows).to_csv(
            OUTPUT_DIR
            / f"occupancy_difference_{temperature}K_minus_{REFERENCE_TEMPERATURE}K.csv",
            index=False,
            float_format="%.8f",
        )

    export_residue_occupancy_long(
        temperatures,
        replica_occupancies,
        common_resids,
        OUTPUT_DIR / "per_residue_occupancy_by_replica.csv",
    )

    mean_sd_rows = []
    for temperature in temperatures:
        for state_idx, state in enumerate(STATE_ORDER):
            for residue_idx, resid in enumerate(common_resids):
                mean_sd_rows.append({
                    "temperature_K": temperature,
                    "resid": int(resid),
                    "secondary_structure": state,
                    "mean_occupancy": float(
                        mean_occupancies[temperature][state_idx, residue_idx]
                    ),
                    "sd_across_replicas": float(
                        sd_occupancies[temperature][state_idx, residue_idx]
                    ),
                })
    pd.DataFrame(mean_sd_rows).to_csv(
        OUTPUT_DIR / "per_residue_occupancy_mean_sd.csv",
        index=False,
        float_format="%.8f",
    )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "run_summary.csv",
        index=False,
        float_format="%.8f",
    )

    plot_global_fraction_summary(
        temperatures,
        replica_global_means,
        OUTPUT_DIR / "global_secondary_structure_fraction_summary.png",
    )

    print("\nCompleted successfully.")
    print(f"All results are in:\n{OUTPUT_DIR}")
    print("\nImportant outputs:")
    print("  occupancy_heatmap_*K.png")
    print("  occupancy_difference_*K_minus_*K.png")
    print("  transition_matrix_*K.png")
    print("  global_secondary_structure_fraction_summary.png")
    print("  timeline_*K_rep*.png")


if __name__ == "__main__":
    main()
