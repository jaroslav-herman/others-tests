#!/usr/bin/env python3
"""
For every eisyFIT export CSV (*_fit_export.csv) in the AEM-WE folder, produce
three single-plot graphs per sample (all curves in ONE axes):

  1. R0 vs Ecell, split by Time  -> one curve per Time, rainbow-colored by
     Time (violet = earliest ... red = latest) with a colorbar
  2. tau1..tau4 vs Ecell, split by Time -> all taus in one rainbow colormap
     (tau1 = violet ... tau4 = red); Time encoded by cycling line style
  3. R0..R4 vs Ecell, split by Time -> same rainbow pattern as the taus

Graphs are saved directly into the AEM-WE data folder.

Usage:
    python plot_r_tau_vs_ecell_all_samples.py
"""

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_GLOB = r"C:\Users\Herman\OneDrive - Univerzita Karlova\AEM-WE\*_fit_export.csv"
OUTPUT_DIR = Path(r"C:\Users\Herman\OneDrive - Univerzita Karlova\AEM-WE")

TAU_COLS = ["tau1", "tau2", "tau3", "tau4"]
R_COLS = ["R0", "R1", "R2", "R3", "R4"]

PLOT_DPI = 150
LINESTYLES = ["-", "--", "-.", ":"]


# ============================================================================
# HELPERS
# ============================================================================

def rainbow_violet_to_red(n):
    """n colors from violet (index 0) to red (index n-1) on the rainbow map."""
    return plt.cm.rainbow(np.linspace(0.0, 1.0, n))


def plot_single_axes(df, y_cols, sample, title, ylabel, out_path, mode):
    """One axes, all curves together.

    mode='time'  : color encodes Time (graph 1, single y col), colorbar shown.
    mode='series': color encodes y_cols index violet->red, line style cycles
                   per Time (graphs 2 and 3).
    """
    df = df.dropna(subset=["Ecell_V", "Time"]).copy()
    times = sorted(df["Time"].unique())

    fig, ax = plt.subplots(figsize=(11, 7.5))

    if mode == "time":
        col = y_cols[0]
        norm = Normalize(vmin=times[0], vmax=times[-1])
        cmap = plt.cm.rainbow  # 0 -> violet, 1 -> red
        for t in times:
            g = df[df["Time"] == t].sort_values("Ecell_V")
            g = g.dropna(subset=[col])
            g = g[np.isfinite(g[col]) & (g[col] > 0)]
            if len(g):
                ax.plot(g["Ecell_V"], g[col], "-o", markersize=3, linewidth=1.2,
                        alpha=0.85, color=cmap(norm(t)))
        sm = ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Time")
    else:
        series_colors = rainbow_violet_to_red(len(y_cols))
        for ti, t in enumerate(times):
            g = df[df["Time"] == t].sort_values("Ecell_V")
            ls = LINESTYLES[ti % len(LINESTYLES)]
            for col, c in zip(y_cols, series_colors):
                gg = g.dropna(subset=[col])
                gg = gg[np.isfinite(gg[col]) & (gg[col] > 0)]
                if len(gg):
                    ax.plot(gg["Ecell_V"], gg[col], ls, marker="o", markersize=3,
                            linewidth=1.1, alpha=0.85, color=c)
        handles = [Line2D([0], [0], color=c, marker="o", label=col)
                   for col, c in zip(y_cols, series_colors)]
        ax.legend(handles=handles, fontsize=9, loc="best", title="series")
        ax.set_title(ax.get_title())  # no-op, keep title below
        ax.text(0.99, 0.01,
                "line style cycles - -- -. : with increasing Time",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                color="gray")

    ax.set_yscale("log")
    ax.set_xlabel("Ecell (V)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Sample {sample}: {title}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main():
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        raise SystemExit(f"No files matched: {DATA_GLOB}")
    print(f"Found {len(files)} eisyFIT export CSVs")

    for f in files:
        sample = Path(f).name.split("_")[0]
        df = pd.read_csv(f, encoding="utf-8-sig")
        print(f"Processing {Path(f).name} ({len(df)} rows)")

        plot_single_axes(
            df, ["R0"], sample,
            "R0 vs Ecell, split by Time", "R0 (Ohm)",
            OUTPUT_DIR / f"{sample}_R0_vs_Ecell_by_Time.png",
            mode="time",
        )
        plot_single_axes(
            df, [c for c in TAU_COLS if c in df.columns], sample,
            "tau1-tau4 vs Ecell, split by Time (violet->red = tau1->tau4)",
            "tau (s)",
            OUTPUT_DIR / f"{sample}_tau_vs_Ecell_by_Time.png",
            mode="series",
        )
        plot_single_axes(
            df, [c for c in R_COLS if c in df.columns], sample,
            "R0-R4 vs Ecell, split by Time (violet->red = R0->R4)",
            "R (Ohm)",
            OUTPUT_DIR / f"{sample}_R_vs_Ecell_by_Time.png",
            mode="series",
        )

    print(f"Done. Graphs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
