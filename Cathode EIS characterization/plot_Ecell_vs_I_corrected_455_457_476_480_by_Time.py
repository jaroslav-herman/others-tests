"""
Plot Ecell/V vs I/mA (anode IV curves) for cathode samples 455, 457, 476, 480
from eisyFIT fit-export CSVs, with iR corrections using R0 and R0+R2.

For each Time = 1..5 a separate PNG is produced containing 3 subplots:
  1. uncorrected:          Ecell vs I
  2. iR-corrected (R0):    Ecell - integral R0 dI  vs I
  3. iR-corrected (R0+R2): Ecell - integral (R0+R2) dI vs I

Each subplot shows one curve per sample (455, 457, 476, 480).
The iR correction is the cumulative trapezoidal integral of R(I) dI computed
per Time group (R changes with I), NOT the simple I*R product.
Short-circuit correction: per Time group, I_sc = average of the interpolated
current at Ecell = 1.36 V and 1.40 V; I_sc is subtracted from the current
array (all plots use I - I_sc).
Only datapoints with Ecell <= 1.61 V are used.

Input : <BASE_DIR>/<sample>_fit_export.csv   (samples 455, 457, 476, 480)
Output: <OUT_DIR>/Time_<t>_corrected_comparison.png   (t = 1..5)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk"
OUT_DIR = os.path.join(BASE_DIR, "Preliminary graphs",
                       "Anode IV curve for different cathodes")
SAMPLES = [455, 457, 476, 480]
TIMES = [1, 2, 3, 4, 5]
ECELL_MAX = 1.61                          # V – upper limit for datapoints

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load each sample and compute the cumulative-integral iR corrections
# ---------------------------------------------------------------------------
corrected = {}
for s in SAMPLES:
    csv_path = os.path.join(BASE_DIR, f"{s}_fit_export.csv")
    df = pd.read_csv(csv_path)

    # Keep only datapoints with Ecell <= ECELL_MAX
    df = df[df["Ecell_V"] <= ECELL_MAX].copy()

    # iR correction by INTEGRATION: dE = integral_0^I R(I') dI'  (R changes
    # with I). Done per Time group (each Time is a separate I-V curve),
    # trapezoidal rule.
    df = df.sort_values(["Time", "I_mA"])
    df["int_R0_dI"] = 0.0
    df["int_R2_dI"] = 0.0
    for _t, idx in df.groupby("Time").groups.items():
        sub = df.loc[idx]
        I = np.concatenate([[0.0], sub["I_mA"].to_numpy() / 1000.0])   # A, prepend I=0
        R0 = np.concatenate([[sub["R0"].iloc[0]], sub["R0"].to_numpy()])
        R2 = np.concatenate([[sub["R2"].iloc[0]], sub["R2"].to_numpy()])
        dI = np.diff(I)
        df.loc[sub.index, "int_R0_dI"] = \
            np.concatenate([[0.0], np.cumsum(0.5 * (R0[1:] + R0[:-1]) * dI)])[1:]
        df.loc[sub.index, "int_R2_dI"] = \
            np.concatenate([[0.0], np.cumsum(0.5 * (R2[1:] + R2[:-1]) * dI)])[1:]

    # iR-corrected voltages (integrated ohmic/polarization drop)
    df["E_iR_R0"] = df["Ecell_V"] - df["int_R0_dI"]
    df["E_iR_R0_R2"] = df["Ecell_V"] - df["int_R0_dI"] - df["int_R2_dI"]

    # Short-circuit correction per Time group: I_sc = mean of interpolated
    # current at Ecell = 1.36 V and 1.40 V; subtracted from the current array.
    df["I_sc_mA"] = 0.0
    for _t, idx in df.groupby("Time").groups.items():
        sub_e = df.loc[idx].sort_values("Ecell_V")
        i_sc = 0.5 * (float(np.interp(1.36, sub_e["Ecell_V"], sub_e["I_mA"]))
                      + float(np.interp(1.40, sub_e["Ecell_V"], sub_e["I_mA"])))
        df.loc[idx, "I_sc_mA"] = i_sc
    df["I_mA_sc"] = df["I_mA"] - df["I_sc_mA"]

    corrected[s] = df
    print(f"loaded {csv_path} ({len(df)} points after Ecell <= {ECELL_MAX} V filter)")

# ---------------------------------------------------------------------------
# Plot one file per Time, with the 3 correction cases as subplots
# ---------------------------------------------------------------------------
colors = dict(zip(SAMPLES, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))

panels = [
    ("Ecell_V", "Ecell (uncorrected) / V"),
    ("E_iR_R0", "Ecell − ∫R0 dI / V"),
    ("E_iR_R0_R2", "Ecell − ∫(R0+R2) dI / V"),
]

for t in TIMES:
    fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)

    for s in SAMPLES:
        sub = corrected[s][corrected[s]["Time"] == t].sort_values("I_mA_sc")
        if sub.empty:
            print(f"  warning: sample {s} has no data for Time={t}")
            continue
        for ax, (col, _ylab) in zip(axes, panels):
            ax.plot(sub["I_mA_sc"], sub[col], "o-", ms=3, lw=1,
                    color=colors[s], label=f"sample {s}")

    for ax, (_col, ylab) in zip(axes, panels):
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_title(f"Anode IV curve for different cathodes – Time {t} "
                      f"(Ecell ≤ {ECELL_MAX} V, I − I_sc)")
    axes[-1].set_xlabel("I − I_sc / mA")
    fig.tight_layout()

    out_png = os.path.join(OUT_DIR, f"Time_{t}_corrected_comparison.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  -> saved {out_png}")

print("Done.")
