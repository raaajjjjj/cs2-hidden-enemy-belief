from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cs2_belief.metrics import CalibrationBins


def plot_reliability_diagram(
    bins: CalibrationBins,
    title: str,
    out_path: str | Path,
    xlabel: str = "Predicted expected count (K * p_c)",
    ylabel: str = "Empirical enemy count per cell",
) -> None:
    """Save an equal-mass reliability diagram with bin sample counts."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.5, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    nonempty = bins.bin_counts > 0
    max_val = max(
        0.1,
        float(np.max(bins.bin_confs[nonempty])) if np.any(nonempty) else 1.0,
        float(np.max(bins.bin_accs[nonempty])) if np.any(nonempty) else 1.0,
    )
    ax1.plot([0, max_val * 1.05], [0, max_val * 1.05], "--", color="gray", label="Perfect calibration")
    ax1.plot(
        bins.bin_confs[nonempty],
        bins.bin_accs[nonempty],
        marker="o",
        linewidth=2,
        label=f"Model (ECE={bins.ece:.4f})",
    )
    ax1.set_ylabel(ylabel)
    ax1.set_title(title, fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    centers = bins.bin_confs[nonempty]
    widths = max_val * 0.04
    counts_ne = bins.bin_counts[nonempty]
    ax2.bar(centers, counts_ne, width=widths, edgecolor="black", alpha=0.7)
    if len(counts_ne) > 0 and np.max(counts_ne) / max(1, np.min(counts_ne)) > 10:
        ax2.set_yscale("log")
    else:
        ax2.set_ylim(0, max(1, int(np.max(counts_ne))) * 1.2)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Cell count")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_belief_heatmap_frame(
    cell_centroids: np.ndarray,
    probs: np.ndarray,
    ally_positions: np.ndarray | None,
    unseen_enemy_positions: np.ndarray | None,
    title: str,
    out_path: str | Path,
) -> None:
    """Render a 2D top-down belief heatmap over cell centroids with true unseen positions."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        cell_centroids[:, 0],
        cell_centroids[:, 1],
        c=probs,
        cmap="inferno",
        s=90,
        alpha=0.88,
    )
    plt.colorbar(sc, ax=ax, label="Predicted probability")

    if ally_positions is not None and len(ally_positions) > 0:
        ax.scatter(
            ally_positions[:, 0],
            ally_positions[:, 1],
            c="cyan",
            marker="^",
            s=110,
            edgecolors="black",
            label="Allies",
        )
    if unseen_enemy_positions is not None and len(unseen_enemy_positions) > 0:
        ax.scatter(
            unseen_enemy_positions[:, 0],
            unseen_enemy_positions[:, 1],
            c="lime",
            marker="x",
            s=120,
            linewidths=2.5,
            label="True unseen enemies",
        )

    ax.set_title(title)
    ax.set_xlabel("X (Hammer units)")
    ax.set_ylabel("Y (Hammer units)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
