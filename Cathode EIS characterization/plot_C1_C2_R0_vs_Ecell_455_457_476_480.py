"""
Plot fitted EIS parameters C1, C2, R0 and 1/R1 (each to a separate file) as a
function of the short-circuit-corrected current I - I_sc on a log x axis,
for cathode samples 455, 457, 476, 480 and Times 1..5 (one subplot per Time,
one curve per sample). Based on plot_fit_parameters.py.

Short-circuit correction: per Time group, I_sc = average of the interpolated
current at Ecell = 1.36 V and 1.40 V; subtracted from the current array.
For 1/R1 the curve is fitted by a line through the origin y = k*x and the
legend shows the Tafel slope 2.3/k (mV/dec).

Only datapoints with Ecell_V < 1.61 V, 'Cycle mod' > 6 and I - I_sc > 0 are
used. C1, C2 and R0 are plotted on a log x axis; 1/R1 on a LINEAR x axis.

Input : <BASE_DIR>/<sample>_fit_export.csv   (samples 455, 457, 476, 480)
Output: <OUT_DIR>/<param>_vs_I_by_Time.png   (param = C1, C2, R0, 1R1)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wepy.basics as we

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk"
OUT_DIR = os.path.join(BASE_DIR, "Preliminary graphs", "Fit parameters vs I")
SAMPLES = ["455_fit_export", "457_fit_export", "476_fit_export", "480_fit_export"]
PARAMS = ["C1", "C2", "R0", "1/R1"]
TIMES = [1, 2, 3, 4, 5]
ECELL_MAX = 1.61                          # V – upper limit for datapoints

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load the fit-export CSVs (same loading style as plot_fit_parameters.py)
# ---------------------------------------------------------------------------
files = we.load_files(BASE_DIR, SAMPLES, extension=".csv", mode="any")
print(files)

data = {}
for f in files:
    name = os.path.basename(f).split("_fit_export")[0]      # sample number
    df = pd.read_csv(f, sep=",")
    df = df[df["Ecell_V"] < ECELL_MAX].copy()
    # keep only cycles with 'Cycle mod' > 6 (column name varies: "Cycle mod <N>")
    cycle_col = next(c for c in df.columns if c.startswith("Cycle mod"))
    df = df[df[cycle_col] > 6].copy()

    # Short-circuit correction per Time group: I_sc = mean of interpolated
    # current at Ecell = 1.36 V and 1.40 V; subtracted from the current array.
    df["I_sc_mA"] = 0.0
    for _t, idx in df.groupby("Time").groups.items():
        sub_e = df.loc[idx].sort_values("Ecell_V")
        i_sc = 0.5 * (float(np.interp(1.36, sub_e["Ecell_V"], sub_e["I_mA"]))
                      + float(np.interp(1.40, sub_e["Ecell_V"], sub_e["I_mA"])))
        df.loc[idx, "I_sc_mA"] = i_sc
    df["I_mA_sc"] = df["I_mA"] - df["I_sc_mA"]

    data[name] = df

names = sorted(data)
colors = dict(zip(names, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))

# ---------------------------------------------------------------------------
# One file per parameter, one subplot per Time, one curve per sample
# ---------------------------------------------------------------------------
for param in PARAMS:
    fname = param.replace("/", "")          # "1/R1" -> "1R1" for the filename
    fig, axes = plt.subplots(len(TIMES), 1, figsize=(8, 3 * len(TIMES)), sharex=True)
    for ax, t in zip(axes, TIMES):
        for name in names:
            sub = data[name][(data[name]["Time"] == t)
                             & (data[name]["I_mA_sc"] > 0)].sort_values("I_mA_sc")
            if sub.empty:
                print(f"  warning: sample {name} has no I-I_sc>0 data for Time={t}")
                continue
            y = 1.0 / sub["R1"] if param == "1/R1" else sub[param]
            label = f"sample {name}"
            if param == "1/R1":
                # fit y = k*x through the origin; Tafel slope = 2.3/k
                x = sub["I_mA_sc"].to_numpy()[:-5]
                yy = y.to_numpy()[:-5]
                k = float(np.sum(x * yy) / np.sum(x * x))
                tafel = 2.3 / k
                label += f"  (2.3/k = {tafel:.1f} mV/dec)"
                ax.plot(x, k * x, "-", lw=1.5, alpha=0.6, color=colors[name])
                print(f"  {param} sample {name} Time={t}: k = {k:.6g} 1/(ohm*mA), "
                      f"2.3/k = {tafel:.1f} mV/dec")
                ax.plot(sub["I_mA_sc"], y, "o-", ms=3, lw=1,
                        color=colors[name], label=label)      # LINEAR x axis
            else:
                ax.semilogx(sub["I_mA_sc"], y, "o-", ms=3, lw=1,
                            color=colors[name], label=label)      # log x axis
        ax.set_ylabel(param)
        ax.set_title(f"Time {t}")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=8)
    xlab = "I − I_sc / mA" + ("" if param == "1/R1" else " (log scale)")
    axes[-1].set_xlabel(xlab)
    fig.suptitle(f"{param} vs I − I_sc (Ecell < {ECELL_MAX} V, Cycle mod > 6, "
                 + ("linear I axis)" if param == "1/R1" else "log I axis)"))
    fig.tight_layout()

    out_png = os.path.join(OUT_DIR, f"{fname}_vs_I_by_Time.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  -> saved {out_png}")

print("Done.")
