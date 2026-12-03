"""
Plot fitted EIS parameters C1, C2 and R0 (each to a separate file) as a
function of Ecell_V for cathode samples 455, 457, 476, 480 and Times 1..5
(one subplot per Time, one curve per sample). Based on plot_fit_parameters.py.

Only datapoints with Ecell_V < 1.61 V are used.

Input : <BASE_DIR>/<sample>_fit_export.csv   (samples 455, 457, 476, 480)
Output: <OUT_DIR>/<param>_vs_Ecell_by_Time.png   (param = C1, C2, R0)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import wepy.basics as we

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk"
OUT_DIR = os.path.join(BASE_DIR, "Preliminary graphs", "Fit parameters vs Ecell")
SAMPLES = ["455_fit_export", "457_fit_export", "476_fit_export", "480_fit_export"]
PARAMS = ["C1", "C2", "R0"]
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
    df = df[df["Ecell_V"] < ECELL_MAX]
    data[name] = df

names = sorted(data)
colors = dict(zip(names, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))

# ---------------------------------------------------------------------------
# One file per parameter, one subplot per Time, one curve per sample
# ---------------------------------------------------------------------------
for param in PARAMS:
    fig, axes = plt.subplots(len(TIMES), 1, figsize=(8, 3 * len(TIMES)), sharex=True)
    for ax, t in zip(axes, TIMES):
        for name in names:
            sub = data[name][data[name]["Time"] == t].sort_values("Ecell_V")
            if sub.empty:
                print(f"  warning: sample {name} has no data for Time={t}")
                continue
            ax.plot(sub["Ecell_V"], sub[param], "o-", ms=3, lw=1,
                    color=colors[name], label=f"sample {name}")
        ax.set_ylabel(param)
        ax.set_title(f"Time {t}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Ecell / V")
    fig.suptitle(f"{param} vs Ecell (Ecell < {ECELL_MAX} V)")
    fig.tight_layout()

    out_png = os.path.join(OUT_DIR, f"{param}_vs_Ecell_by_Time.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  -> saved {out_png}")

print("Done.")
