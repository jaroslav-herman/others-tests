#!/usr/bin/env python3
"""
For every eisyFIT export CSV (*_fit_export.csv) in the AEM-WE folder, produce
three single-plot graphs per sample (all curves in ONE axes):

  1. R0 vs Ecell, split by Time  -> one curve per Time on a LINEAR y scale,
     rainbow-colored by Time (violet = earliest ... red = latest), colorbar
  2. tau1..tau4 vs Ecell, split by Time -> each tau gets its own color
     gradient over Time: tau1 red->orange, tau2 orange->green,
     tau3 green->blue, tau4 blue->purple
  3. R0..R4 vs Ecell, split by Time -> R0 in shades of black (black->gray),
     R1..R4 use the same gradients as tau1..tau4

Graphs are saved directly into the data folder.

Usage:
    python plot_r_tau_vs_ecell_all_samples.py [data_glob] [output_dir]
    # defaults: AEM-WE folder, graphs saved next to the CSVs
"""

import glob
import sys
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

DATA_GLOB = (
    sys.argv[1]
    if len(sys.argv) > 1
    else r"C:\Users\Herman\OneDrive - Univerzita Karlova\AEM-WE\*_fit_export.csv"
)
OUTPUT_DIR = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else Path(r"C:\Users\Herman\OneDrive - Univerzita Karlova\AEM-WE")
)

TAU_COLS = ["tau1", "tau2", "tau3", "tau4"]
R_COLS = ["R0", "R1", "R2", "R3", "R4"]

PLOT_DPI = 150

# Sample names from the shared Google Sheet 'electrolyzer_samples'
# (file ID 1ycoCdaol3zYWx8PDTvrI30eZV0nuC7ooFpEvz9qOlds), Sample Number -> Sample Name.
# Empty name -> plot title falls back to the bare sample number.
SAMPLE_NAMES = {
    "271": "", "287": "", "399": "",
    "400": "400_V_V Ni in He sputtering, 3h, short act, RDC 1026",
    "407": "", "424": "424_VI_VI_NiPTL_onbothanodecathode",
    "450": "Ni on SS PTL", "461": "NiFe", "463": "SS_PTL-ONLY_both_sides",
    "472": "NiO_300C_Irvine", "474": "Ni_on_Ni_PTL",
    "486": "Ni90nm_on_etched_PIPERION", "490": "PIPERION_WITHOUT_ACTIVATION",
    "491": "CoNi_t3", "498": "Ni90nm(100)_non-etched_piperion",
    "499": "Ni90nm(100)_on_etched_piperion", "505": "Ni90nm(100)_non-etched_piperion",
    "515": "NiFe_Devi", "516": "Ni_Bekaert_PTL_no_sputtering",
    "524": "Ni_90nm_on_plain", "525": "Ni_90nm_on_Ni_PTL",
    "529": "Ni_PTL_on_plain_AEM", "530": "Ni_90nm_on_etched",
    "535": "aem_ti_ptl_no_pt",
    "453": "cathode etching 140 min", "455": "cathode_etching_series_35min",
    "457": "cathode_etching_series_0min", "467": "cathode_etching_series_20min",
    "468": "cathode_etching_series_210min", "476": "cathode_etching_series_70min",
    "480": "cathode_etching_series_210min",
}


def sample_label(sample):
    name = SAMPLE_NAMES.get(sample, "")
    return f"{sample} ({name})" if name else sample


# ============================================================================
# HELPERS
# ============================================================================

def series_segment(i, n):
    """Rainbow segment [start, end] for series i of n.

    rainbow(1)=red ... rainbow(0)=violet, so series 0 gets red->orange,
    the last series gets blue->violet.
    """
    return 1.0 - (i + 1) / n, 1.0 - i / n  # (low, high) in rainbow coords


def plot_single_axes(df, y_cols, sample, title, ylabel, out_path, mode,
                     log_y=True):
    """One axes, all curves together.

    mode='time'  : color encodes Time (graph 1, single y col), colorbar shown.
    mode='series': each series gets its own color gradient over Time
                   (graphs 2 and 3).
    """
    # 'Time' (capital T) is the time-evolution index; fall back to the
    # per-measurement timestamp 'time/s' when 'Time' is absent (e.g. 535),
    # or to a single group when neither exists.
    time_col = "Time" if "Time" in df.columns else ("time/s" if "time/s" in df.columns else None)
    if time_col is None:
        df["Time"] = 1
        time_col = "Time"
    df = df.dropna(subset=["Ecell_V", time_col]).copy()
    times = sorted(df[time_col].unique())
    tnorm = Normalize(vmin=times[0], vmax=times[-1])

    fig, ax = plt.subplots(figsize=(11, 7.5))

    if mode == "time":
        col = y_cols[0]
        cmap = plt.cm.rainbow  # 0 -> violet, 1 -> red
        for t in times:
            g = df[df[time_col] == t].sort_values("Ecell_V")
            g = g.dropna(subset=[col])
            g = g[np.isfinite(g[col]) & (g[col] > 0)]
            if len(g):
                ax.plot(g["Ecell_V"], g[col], "-o", markersize=3, linewidth=1.2,
                        alpha=0.85, color=cmap(tnorm(t)))
        sm = ScalarMappable(cmap=cmap, norm=tnorm)
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(time_col)
    else:
        n = len(y_cols)
        for si, col in enumerate(y_cols):
            # R0 (first series of the R graph) -> shades of black
            if col == "R0" and n > 1:
                cmap, lo, hi = plt.cm.gray, 0.0, 0.65
            else:
                cmap = plt.cm.rainbow
                # R1..R4 reuse the tau1..tau4 gradients (skip R0 slot)
                idx = si - 1 if y_cols[0] == "R0" else si
                lo, hi = series_segment(idx, n - 1 if y_cols[0] == "R0" else n)
            for t in times:
                g = df[df[time_col] == t].sort_values("Ecell_V")
                gg = g.dropna(subset=[col])
                gg = gg[np.isfinite(gg[col]) & (gg[col] > 0)]
                if len(gg):
                    frac = tnorm(t)
                    ax.plot(gg["Ecell_V"], gg[col], "-o", markersize=3,
                            linewidth=1.1, alpha=0.9,
                            color=cmap(lo + (hi - lo) * frac))
        # legend: one entry per series, colored at the segment midpoint
        handles = []
        for si, col in enumerate(y_cols):
            if col == "R0" and n > 1:
                c = plt.cm.gray(0.32)
            else:
                cmap = plt.cm.rainbow
                idx = si - 1 if y_cols[0] == "R0" else si
                lo, hi = series_segment(idx, n - 1 if y_cols[0] == "R0" else n)
                c = cmap(0.5 * (lo + hi))
            handles.append(Line2D([0], [0], color=c, marker="o", label=col))
        ax.legend(handles=handles, fontsize=9, loc="best", title="series")
        ax.text(0.99, 0.01,
                "shade within each series encodes Time (start -> end of gradient)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                color="gray")

    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Ecell (V)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    fig.suptitle(sample_label(sample), fontsize=13)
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
            mode="time", log_y=False,
        )
        plot_single_axes(
            df, [c for c in TAU_COLS if c in df.columns], sample,
            "tau1-tau4 vs Ecell, split by Time (per-tau gradient: tau1 red->orange ... tau4 blue->purple)",
            "tau (s)",
            OUTPUT_DIR / f"{sample}_tau_vs_Ecell_by_Time.png",
            mode="series",
        )
        plot_single_axes(
            df, [c for c in R_COLS if c in df.columns], sample,
            "R0-R4 vs Ecell, split by Time (R0 shades of black, R1-R4 = tau1-tau4 gradients)",
            "R (Ohm)",
            OUTPUT_DIR / f"{sample}_R_vs_Ecell_by_Time.png",
            mode="series",
        )

    print(f"Done. Graphs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
