"""Pareto frontier visualization for AP@50 vs Energy/frame vs p95 Latency."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import EpisodeMetrics


def plot_pareto_frontiers(
    results: Sequence[EpisodeMetrics],
    output_path: str | Path,
    deadline_ms: float = 33.0,
    min_ap50: float | None = None,
) -> Path:
    """Generate side-by-side Pareto plots: AP@50 vs Energy/frame and AP@50 vs p95 Latency."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Plot 1: AP@50 vs Energy per frame (mJ)
    ax1 = axes[0]
    for m in results:
        is_urja = m.controller.startswith(("t0_", "t1_", "t2_"))
        marker = "D" if is_urja else "o"
        size = 95 if is_urja else 70
        ax1.scatter(m.energy_per_frame_mj, m.ap50, s=size, marker=marker, label=m.controller)
        ax1.annotate(
            m.controller,
            (m.energy_per_frame_mj, m.ap50),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )
    if min_ap50 is not None:
        ax1.axhline(min_ap50, color="crimson", linestyle="--", linewidth=1.1, label="AP@50 floor")
    ax1.set_title("Accuracy vs. Energy per Frame")
    ax1.set_xlabel("Mean Energy / Frame (mJ) [lower is better]")
    ax1.set_ylabel("AP@50 [higher is better]")
    ax1.grid(True, alpha=0.3)

    # Plot 2: AP@50 vs p95 Latency (ms)
    ax2 = axes[1]
    for m in results:
        is_urja = m.controller.startswith(("t0_", "t1_", "t2_"))
        marker = "D" if is_urja else "o"
        size = 95 if is_urja else 70
        ax2.scatter(m.p95_latency_ms, m.ap50, s=size, marker=marker)
        ax2.annotate(
            m.controller,
            (m.p95_latency_ms, m.ap50),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )
    ax2.axvline(deadline_ms, color="darkorange", linestyle="--", linewidth=1.2, label=f"SLA {deadline_ms} ms")
    if min_ap50 is not None:
        ax2.axhline(min_ap50, color="crimson", linestyle="--", linewidth=1.1)
    ax2.set_title("Accuracy vs. p95 Latency")
    ax2.set_xlabel("p95 Latency (ms) [<= deadline]")
    ax2.set_ylabel("AP@50 [higher is better]")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Urja-Edge Pareto Frontiers (Controllers vs. Baselines)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
