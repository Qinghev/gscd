"""Recreate Figure 1 from the twelve archived FPUT reference trajectories."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluate_fput_recurrence import EVENT_DEFINITION, FIG_DIR, load_test_trajectories, modal_energies
from run_final_benchmarks import SYSTEM_DT


def reference_statistics():
    _, trajectories = load_test_trajectories()
    dt = SYSTEM_DT["fput"]
    if tuple(trajectories.shape) != (12, 20001, 64) or dt != 0.1:
        raise ValueError("Figure 1 requires the released 12 FPUT trajectories at h=0.1")
    energy = np.stack([modal_energies(traj.numpy())[:, 0] for traj in trajectories])
    if not np.isfinite(energy).all() or np.any(energy[:, 0] <= 0):
        raise ValueError("Expected finite mode-1 energies with positive initial values")
    ratio = energy / energy[:, :1]
    deviation = 1e4 * (ratio - 1)
    # Pool time samples and initial conditions in each width-10 window.
    # Windows are left-closed. Include t=2000 in the last one.
    edges = np.arange(0, trajectories.shape[1], round(10 / dt))
    windows = np.split(deviation, edges[1:-1], axis=1)
    bands = np.stack([np.percentile(w, [0, 25, 75, 100]) for w in windows], axis=1)
    return edges * dt, bands, 100 * (1 - ratio.min(axis=1))


def plot(output_dir):
    edges, (low, q1, q3, high), drops = reference_statistics()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.85), width_ratios=[1.35, 1])
    fig.subplots_adjust(left=0.086, right=0.979, bottom=0.22, top=0.82, wspace=0.32)
    for ax, title in zip((left, right), ("(a)  Variation at stored times", "(b)  Maximum observed drop")):
        ax.set_title(title, loc="left", fontsize=9.2, weight="bold", color="#20262b", pad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#566069", linewidth=0.65)
        ax.tick_params(labelsize=7.6, colors="#343e46", length=3, width=0.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e6e7", linewidth=0.6)

    for lo, hi, color, label in [(low, high, "#b2d3db", "Full range"),
                                  (q1, q3, "#357c8e", "Middle 50%")]:
        left.stairs(hi, edges, baseline=lo, fill=True, color=color, label=label)
    left.axhline(0, color="#45545b", linewidth=0.7, linestyle=":")
    left.set(xlim=(0, edges[-1]), ylim=(-3.3, 4.7), yticks=[-2, 0, 2, 4])
    left.set_xticks([0, 500, 1000, 1500, 2000])
    left.set_xlabel("Time", fontsize=8.4)
    left.set_ylabel(r"$10^4\,[E_1(t)/E_1(0)-1]$", fontsize=8.4)
    left.legend(loc="upper left", frameon=False, borderaxespad=0.3, ncol=2, fontsize=7.6, handlelength=1.1, columnspacing=1.3)

    threshold = 100 * (1 - EVENT_DEFINITION["leave_threshold"])
    peak = int(drops.argmax())
    right.set_yscale("log")
    right.set(xlim=(-0.7, 11.6), ylim=(drops.min() / 2, 120), xticks=[0, 2, 4, 6, 8, 10, 11])
    right.set_yticks([1e-4, 1e-2, 1, 100], [r"$10^{-4}$", r"$10^{-2}$", "1", "100"])
    right.scatter(np.arange(len(drops)), drops, color="#276c82", s=17, linewidths=0)
    right.scatter(peak, drops[peak], color="#963f26", s=34, linewidths=0)
    right.annotate(f"{drops[peak]:.4f}%", (peak, drops[peak]), xytext=(0, 15),
                   textcoords="offset points", ha="center", fontsize=7.6, color="#963f26",
                   arrowprops=dict(arrowstyle="-", color="#963f26", lw=0.7))
    right.axhline(threshold, color="#98512f", lw=1, linestyle=(0, (4, 3)))
    right.text(-0.45, threshold * 1.8, f"Departure threshold ({threshold:.0f}%)",
               fontsize=7.6, color="#98512f")
    right.set_xlabel("Initial condition (index)", fontsize=8.4)
    right.set_ylabel("Largest decrease (%)", fontsize=8.4)

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        target = output_dir / f"fput_reference_window.{suffix}"
        fig.savefig(target, dpi=300)
        print(f"Wrote {target}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIG_DIR)
    plot(parser.parse_args().out)
