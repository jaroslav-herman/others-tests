"""
Export the R0+R2-corrected anode IV curves (cathode samples 455, 457, 476,
480) with a log-scale CURRENT axis only (E on a linear axis) and compute
the Tafel slope of each curve.

For each sample and each Time = 1..5:
  - corrected curve  E_iR_R0_R2 = Ecell - integral R0 dI - integral R2 dI
    (cumulative trapezoidal integral per Time group, NOT simple I*R)
  - short-circuit correction: I_sc = average of the interpolated current at
    Ecell = 1.36 V and 1.40 V per Time group, subtracted from the current
    array; all current axes and the Tafel fit use I - I_sc
  - semi-log plot (log10(I - I_sc) vs E_corr); one PNG per Time, all samples
  - Tafel slope from a linear fit  E_corr = a + b*log10(I - I_sc)  over the
    most linear current window (sliding window, best R^2), in mV/dec

Only datapoints with Ecell <= 1.61 V and I - I_sc > 0 are used.

Input : <BASE_DIR>/<sample>_fit_export.csv   (samples 455, 457, 476, 480)
Output: <OUT_DIR>/R0R2_corrected_curves_455_457_476_480.csv
        <OUT_DIR>/Tafel_slopes_R0R2_corrected.csv
        <OUT_DIR>/Time_<t>_R0R2_corrected_logI.png   (t = 1..5)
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
MIN_WINDOW_PTS = 8                        # min points in a Tafel fit window
MIN_WINDOW_DECADES = 0.5                  # min log10(I) span of a window

os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Tafel slope: linear fit E = a + b*log10(I) over the most linear window
# ---------------------------------------------------------------------------
def tafel_fit(I_mA: np.ndarray, E: np.ndarray):
    """Return (slope_mV_per_dec, intercept_V, r2, I_min, I_max, n_pts) or None."""
    mask = I_mA > 0
    I, E = I_mA[mask], E[mask]
    order = np.argsort(I)
    I, E = I[order], E[order]
    x = np.log10(I)
    n = len(x)
    if n < MIN_WINDOW_PTS:
        return None
    best = None
    for w in range(n, MIN_WINDOW_PTS - 1, -1):
        for start in range(0, n - w + 1):
            xs, ys = x[start:start + w], E[start:start + w]
            if xs[-1] - xs[0] < MIN_WINDOW_DECADES:
                continue
            b, a = np.polyfit(xs, ys, 1)
            ss_res = float(np.sum((ys - (a + b * xs)) ** 2))
            ss_tot = float(np.sum((ys - ys.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            if best is None or r2 > best[2]:
                best = (b * 1000.0, a, r2, I[start], I[start + w - 1], w)
    return best


# ---------------------------------------------------------------------------
# Load each sample and compute the cumulative-integral iR corrections
# ---------------------------------------------------------------------------
corrected = {}
for s in SAMPLES:
    csv_path = os.path.join(BASE_DIR, f"{s}_fit_export.csv")
    df = pd.read_csv(csv_path)
    df = df[df["Ecell_V"] <= ECELL_MAX].copy()

    # iR correction by INTEGRATION per Time group (trapezoidal rule)
    df = df.sort_values(["Time", "I_mA"])
    df["int_R0_dI"] = 0.0
    df["int_R2_dI"] = 0.0
    for _t, idx in df.groupby("Time").groups.items():
        sub = df.loc[idx]
        I = sub["I_mA"].to_numpy() / 1000.0
        I = np.concatenate([[0.0], I])   # A, prepend I=0
        R0 = np.concatenate([[sub["R0"].iloc[0]], sub["R0"].to_numpy()])
        R2 = np.concatenate([[sub["R2"].iloc[0]], sub["R2"].to_numpy()])
        dI = np.diff(I)
        df.loc[sub.index, "int_R0_dI"] = \
            np.concatenate([[0.0], np.cumsum(0.5 * (R0[1:] + R0[:-1]) * dI)])[1:]
        df.loc[sub.index, "int_R2_dI"] = \
            np.concatenate([[0.0], np.cumsum(0.5 * (R2[1:] + R2[:-1]) * dI)])[1:]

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
# Export the R0+R2-corrected curves as CSV
# ---------------------------------------------------------------------------
curves = pd.concat(
    [corrected[s][["Time", "I_mA", "I_sc_mA", "I_mA_sc", "Ecell_V", "E_iR_R0_R2"]].assign(sample=s)
     for s in SAMPLES],
    ignore_index=True,
)
curves_path = os.path.join(OUT_DIR, "R0R2_corrected_curves_455_457_476_480.csv")
curves.to_csv(curves_path, index=False)
print(f"  -> saved {curves_path}")

# ---------------------------------------------------------------------------
# Tafel slope per sample x Time
# ---------------------------------------------------------------------------
rows = []
for s in SAMPLES:
    for t in TIMES:
        sub = corrected[s][corrected[s]["Time"] == t].sort_values("I_mA_sc")
        fit = tafel_fit(sub["I_mA_sc"].to_numpy(), sub["E_iR_R0_R2"].to_numpy())
        if fit is None:
            print(f"  warning: sample {s} Time={t}: not enough points for Tafel fit")
            continue
        slope, a, r2, i_min, i_max, npts = fit
        rows.append({"sample": s, "Time": t, "tafel_slope_mV_per_dec": round(slope, 1),
                     "intercept_V": round(a, 4), "R2": round(r2, 5),
                     "I_min_mA": round(i_min, 2), "I_max_mA": round(i_max, 2),
                     "n_points": npts})
        print(f"  sample {s} Time={t}: Tafel slope = {slope:7.1f} mV/dec "
              f"(R2={r2:.5f}, I = {i_min:.1f}..{i_max:.1f} mA, n={npts})")

tafel = pd.DataFrame(rows)
tafel_path = os.path.join(OUT_DIR, "Tafel_slopes_R0R2_corrected.csv")
tafel.to_csv(tafel_path, index=False)
print(f"  -> saved {tafel_path}")

# ---------------------------------------------------------------------------
# Semi-log plots (log current axis only), one per Time, all samples, Tafel slope in legend
# ---------------------------------------------------------------------------
colors = dict(zip(SAMPLES, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
slope_lookup = {(r["sample"], r["Time"]): r["tafel_slope_mV_per_dec"] for r in rows}

for t in TIMES:
    fig, ax = plt.subplots(figsize=(8, 6))
    for s in SAMPLES:
        sub = corrected[s][(corrected[s]["Time"] == t) & (corrected[s]["I_mA_sc"] > 0)]
        sub = sub.sort_values("I_mA_sc")
        if sub.empty:
            print(f"  warning: sample {s} has no I-I_sc>0 data for Time={t}")
            continue
        label = f"sample {s}"
        if (s, t) in slope_lookup:
            label += f"  (Tafel {slope_lookup[(s, t)]:.0f} mV/dec)"
        ax.semilogx(sub["I_mA_sc"], sub["E_iR_R0_R2"], "o-",
                    ms=3, lw=1, color=colors[s], label=label)
    ax.set_xlabel("I − I_sc / mA (log scale)")
    ax.set_ylabel("Ecell − ∫(R0+R2) dI / V")
    ax.set_title(f"R0+R2-corrected anode IV curves (log I axis) – Time {t} "
                 f"(Ecell ≤ {ECELL_MAX} V)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"Time_{t}_R0R2_corrected_logI.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"  -> saved {out_png}")

print("Done.")
