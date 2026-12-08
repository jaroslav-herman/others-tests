r"""Comparison of TR-PEIS fit results (R0, R1, R2 vs time) for two datasets.

Plots the time evolution of the fitted resistances R0, R1 and R2 from the
smooth-interpolation fit exports with error mode "both" (interp + repeated),
one figure with one subplot per parameter and both datasets overlaid.
Parameter errors (given in percent in the *_e columns) are shown as a more
transparent filled band around each curve.

Hardcoded for:
  - ..._PEIS_skip100       (400 points, 10 fpd, every cycle used)
  - ..._PEIS_techs_41_100  (techniques 41-100)
Run with: C:\Users\Herman\Python\others-tests\.venv\Scripts\python.exe <this script>
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- hardcoded input data -------------------------------------------------
BASE = r"C:\Users\Herman\OneDrive - Univerzita Karlova\TRPEIS paper\Review\Paper graphs"
DATASETS = {
    "skip100": os.path.join(
        BASE,
        r"trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_skip100",
        r"interpolation_comparison\smooth",
        r"trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_smooth_4errors_fit_export.csv",
    ),
    "techs_41_100": os.path.join(
        BASE,
        r"trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_techs_41_100",
        r"interpolation_comparison\smooth",
        r"trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_smooth_4errors_fit_export.csv",
    ),
}

ERROR_MODE = "both"          # error mode column: none / interp / repeated / both
SENTINEL = 1e5               # fit-failure cap (e.g. R2 = 999999.99...) -> NaN
PARAMS = ["R0", "R1", "R2"]  # value columns and matching percent-error columns

# --- hardcoded output ------------------------------------------------------
OUT_PNG = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk\python code\R0_R1_R2_time_evolution_smooth_both_skip100_vs_techs_41_100.png"

COLORS = {"skip100": "tab:blue", "techs_41_100": "tab:orange"}


def load_both_mode(path: str) -> pd.DataFrame:
    """Read a smooth_4errors fit export, keep only ERROR_MODE rows, sort by time."""
    df = pd.read_csv(path)
    df = df[df["Errors"] == ERROR_MODE].copy()
    df = df.sort_values("time/s").reset_index(drop=True)
    for p in PARAMS:
        df[p] = df[p].mask(df[p] >= SENTINEL)  # mask sentinel fit failures
    return df


def main() -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

    for label, path in DATASETS.items():
        df = load_both_mode(path)
        t = df["time/s"].to_numpy()
        color = COLORS[label]
        for ax, p in zip(axes, PARAMS):
            y = df[p].to_numpy(dtype=float)
            e_pct = df[f"{p}_e"].to_numpy(dtype=float)  # errors are in percent
            band = y * e_pct / 100.0
            ax.fill_between(t, y - band, y + band, color=color, alpha=0.25,
                            linewidth=0, label=f"{label} ±err" if p == "R0" else None)
            ax.plot(t, y, color=color, lw=1.5, label=label if p == "R0" else None)

    for ax, p in zip(axes, PARAMS):
        ax.set_ylabel(f"{p} ($\\Omega$)")
        ax.grid(True, alpha=0.3)
    axes[0].set_title('Fit parameters vs time — smooth interpolation, error mode "both"')
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("time (s)")

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"saved: {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
