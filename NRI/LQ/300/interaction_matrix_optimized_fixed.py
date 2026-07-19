import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ============================================================
# Fixed settings: run directly with
#     python interaction_matrix_optimized_fixed.py
# ============================================================
NUM_RESIDUES = 441
FILENAME = "logs/out_probs_train.npy"
THRESHOLD = 0.1
OUTPUT_DIR = "logs"

# Residue intervals use Python slicing: [start, end).
# Revise these boundaries if the βα1-βα8 annotations change.
MODULES = {
    "βα1": (11, 71),     # 1-11
    "βα2": (75, 111),       # 12-34
    "βα3": (114, 154),      # 35-47
    "βα4": (160, 211),       # 48-70
    "βα5": (216, 255),      # 71-90
    "βα6": (291, 342),      # 91-109 (包含下方的 DRY 基序)
    "βα7": (347, 388),    # 110-126
    "βα8": (394, 441)     # 127-152
}


def load_interaction_matrix(apply_threshold=False):
    """Load learned edge probabilities and restore the N x N matrix."""
    values = np.load(FILENAME)

    if values.ndim != 3 or values.shape[2] < 4:
        raise ValueError(
            "Expected array shape [num_samples, num_edges, >=4 edge_types], "
            f"but received {values.shape}."
        )

    # Edge type 0 means no interaction; edge types 1-3 are interactions.
    interaction_probs = values[:, :, 1:4].sum(axis=2)
    mean_probs = interaction_probs.mean(axis=0)

    expected_edges = NUM_RESIDUES * (NUM_RESIDUES - 1)
    if mean_probs.size != expected_edges:
        raise ValueError(
            f"The file contains {mean_probs.size} directed edges, but "
            f"NUM_RESIDUES={NUM_RESIDUES} requires {expected_edges}.\n"
            "Please check NUM_RESIDUES or FILENAME at the top of the script."
        )

    matrix = np.zeros((NUM_RESIDUES, NUM_RESIDUES), dtype=float)
    off_diagonal = ~np.eye(NUM_RESIDUES, dtype=bool)
    matrix[off_diagonal] = mean_probs

    if apply_threshold:
        matrix = matrix.copy()
        matrix[matrix < THRESHOLD] = 0.0

    return matrix


def validate_modules(modules):
    """Clip module boundaries to the sequence and remove invalid intervals."""
    valid = {}
    for name, (start, end) in modules.items():
        start = max(0, int(start))
        end = min(NUM_RESIDUES, int(end))
        if start < end:
            valid[name] = (start, end)
        else:
            print(f"Warning: skipped invalid module {name}: ({start}, {end})")
    return valid


def calculate_module_interactions(residue_matrix, modules):
    """Calculate mean interaction strength between every pair of βα modules."""
    names = list(modules.keys())
    module_matrix = np.zeros((len(names), len(names)), dtype=float)

    for i, name_i in enumerate(names):
        start_i, end_i = modules[name_i]
        for j, name_j in enumerate(names):
            start_j, end_j = modules[name_j]

            if i == j:
                # Keep diagonal at zero to emphasize inter-module interactions.
                module_matrix[i, j] = 0.0
                continue

            block = residue_matrix[start_i:end_i, start_j:end_j]
            module_matrix[i, j] = block.mean() if block.size else 0.0

    return module_matrix, names


def style_colorbar(heatmap_ax, label):
    """Make the color bar clear and publication-ready."""
    colorbar = heatmap_ax.collections[0].colorbar
    colorbar.set_label(label, fontsize=11, labelpad=12)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    colorbar.ax.tick_params(labelsize=9)


def add_module_annotations(ax, modules):
    """Mark βα1-βα8 positions on both axes of the residue-level matrix."""
    labels = list(modules.keys())
    centers = [(start + end) / 2.0 for start, end in modules.values()]

    # Residue index ticks on bottom and left.
    residue_ticks = np.arange(0, NUM_RESIDUES, 50)
    if residue_ticks[-1] != NUM_RESIDUES - 1:
        residue_ticks = np.append(residue_ticks, NUM_RESIDUES - 1)

    ax.set_xticks(residue_ticks + 0.5)
    ax.set_xticklabels(residue_ticks, rotation=0, fontsize=8)
    ax.set_yticks(residue_ticks + 0.5)
    ax.set_yticklabels(residue_ticks, rotation=0, fontsize=8)

    # Module labels on the top axis.
    top_ax = ax.secondary_xaxis("top")
    top_ax.set_xticks(centers)
    top_ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    top_ax.set_xlabel("Barrel structural modules", fontsize=11, labelpad=8)
    top_ax.tick_params(axis="x", length=0, pad=4)

    # Module labels on the right axis.
    right_ax = ax.secondary_yaxis("right")
    right_ax.set_yticks(centers)
    right_ax.set_yticklabels(labels, fontsize=10, fontweight="bold", rotation=0)
    right_ax.set_ylabel("Barrel structural modules", fontsize=11, labelpad=12)
    right_ax.tick_params(axis="y", length=0, pad=4)

    # Draw boundaries around all βα modules.
    boundaries = sorted({value for interval in modules.values() for value in interval})
    for boundary in boundaries:
        ax.axvline(boundary, color="black", linewidth=0.55, alpha=0.65)
        ax.axhline(boundary, color="black", linewidth=0.55, alpha=0.65)



def draw_residue_heatmap(matrix, modules):
    """Draw residue-level matrix with color bar and βα1-βα8 annotations."""
    fig, ax = plt.subplots(figsize=(12, 10))

    heatmap_ax = sns.heatmap(
        matrix,
        ax=ax,
        cmap="Reds",
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0,
        cbar=True,
        cbar_kws={
            "ticks": np.linspace(0.0, 1.0, 6),
            "shrink": 0.88,
            "pad": 0.035,
        },
    )

    style_colorbar(heatmap_ax, "Inferred interaction strength")
    add_module_annotations(ax, modules)

    ax.set_title("Residue-Level Interaction Matrix", fontsize=15, pad=18)
    ax.set_xlabel("Residue index", fontsize=11)
    ax.set_ylabel("Residue index", fontsize=11)

    png_path = os.path.join(OUTPUT_DIR, "residue_interaction_matrix.png")
    pdf_path = os.path.join(OUTPUT_DIR, "residue_interaction_matrix.pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)



def draw_module_heatmap(module_matrix, module_names):
    """Draw the 8 x 8 βα module interaction matrix with a clear color bar."""
    displayed = module_matrix.copy()
    displayed[displayed < THRESHOLD] = 0.0

    fig, ax = plt.subplots(figsize=(9, 7.8))

    heatmap_ax = sns.heatmap(
        displayed,
        ax=ax,
        cmap="Reds",
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=1.0,
        linecolor="white",
        xticklabels=module_names,
        yticklabels=module_names,
        cbar=True,
        cbar_kws={
            "ticks": np.linspace(0.0, 1.0, 6),
            "shrink": 0.88,
            "pad": 0.04,
        },
    )

    style_colorbar(heatmap_ax, "Mean inferred interaction strength")

    ax.set_title("Module-Level Interaction Matrix", fontsize=15, pad=14)
    ax.set_xlabel("Source barrel module", fontsize=11)
    ax.set_ylabel("Target barrel module", fontsize=11)
    ax.tick_params(axis="x", labelrotation=0, labelsize=10)
    ax.tick_params(axis="y", labelrotation=0, labelsize=10)

    png_path = os.path.join(OUTPUT_DIR, "module_interaction_matrix.png")
    pdf_path = os.path.join(OUTPUT_DIR, "module_interaction_matrix.pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    modules = validate_modules(MODULES)

    print(f"NUM_RESIDUES = {NUM_RESIDUES}")
    print(f"FILENAME     = {FILENAME}")
    print(f"THRESHOLD    = {THRESHOLD}")
    print(f"OUTPUT_DIR   = {OUTPUT_DIR}")

    print("Generating residue-level interaction matrix...")
    raw_matrix = load_interaction_matrix(apply_threshold=False)
    displayed_residue_matrix = raw_matrix.copy()
    displayed_residue_matrix[displayed_residue_matrix < THRESHOLD] = 0.0
    draw_residue_heatmap(displayed_residue_matrix, modules)

    print("Generating module-level interaction matrix...")
    module_matrix, module_names = calculate_module_interactions(raw_matrix, modules)
    draw_module_heatmap(module_matrix, module_names)

    # Save raw numerical matrices for downstream analysis.
    np.save(os.path.join(OUTPUT_DIR, "residue_interaction_matrix.npy"), raw_matrix)
    np.save(os.path.join(OUTPUT_DIR, "module_interaction_matrix.npy"), module_matrix)

    print("Done. Output files:")
    print("  logs/residue_interaction_matrix.png")
    print("  logs/residue_interaction_matrix.pdf")
    print("  logs/module_interaction_matrix.png")
    print("  logs/module_interaction_matrix.pdf")
    print("  logs/residue_interaction_matrix.npy")
    print("  logs/module_interaction_matrix.npy")


if __name__ == "__main__":
    main()
