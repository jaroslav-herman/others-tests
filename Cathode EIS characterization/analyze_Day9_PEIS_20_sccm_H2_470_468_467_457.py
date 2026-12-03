"""
Day9 PEIS at 20 sccm H2 (GDE, nGDL) – full analysis of the eisyFIT fit export.

Data are split only by Sample (470, 468, 467, 457), not by Time; each sample
is one I-V curve. Sample 470 was fitted without R2, so R2 is filled with 0
for the corrections. Short-circuit correction: per sample, I_sc = average of
the interpolated current at Ecell = 1.36 V and 1.40 V, subtracted from the
current array; all current axes and Tafel fits use I - I_sc.
The Tafel fit range is set via TAFEL_I_MIN_MA / TAFEL_I_MAX_MA at the top
of the script (None = whole curve).

Produces (all in the same folder as the input CSV):
  - C1 and R0 vs current (log I axis) and vs Ecell:  <param>_vs_I.png,
    <param>_vs_Ecell.png
  - IV curves uncorrected / R0-corrected / R0+R2-corrected (cumulative
    integral of R dI per sample, NOT simple I*R):  IV_curves_corrected_comparison.png
  - 1/R1 vs I (linear axis) with y = k*x fit, 2.3/k in legend:  invR1_vs_I.png
  - Tafel fit of the R0+R2-corrected IV curves on a log I axis (E vs log10 I
    with the best-R^2 window fit line):  Tafel_fit_IV_R0R2_logI.png
  - Tafel slopes from 1/R1 (2.3/k) and from the R0+R2-corrected IV curve
    (E vs log10 I, best-R^2 sliding window):  Tafel_slopes_Day9_PEIS_20_sccm_H2.csv

Input : Day9_PEIS_20_sccm_H2_fit_export.csv
Output: same folder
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
BASE_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk\Preliminary graphs\GDE,nGDL 20 sccm H2"
IN_CSV = os.path.join(BASE_DIR, "Day9_PEIS_20_sccm_H2_fit_export.csv")
OUT_DIR = BASE_DIR
ECELL_MAX = 1.61                          # V – upper limit for datapoints
MIN_WINDOW_PTS = 5                        # min points in an IV Tafel window
MIN_WINDOW_DECADES = 0.5                  # min log10(I) span of a window

# --- Tafel fit range: set these two numbers to restrict the current window
# --- used for BOTH Tafel fits (1/R1 and corrected IV). If either is set, the
# --- fit is a single line over exactly that window; if both are None, the
# --- IV Tafel slope is auto-selected (best-R^2 sliding window).
TAFEL_I_MIN_MA = 10                    # e.g. 20.0
TAFEL_I_MAX_MA = 999                     # e.g. 600.0


def tafel_fit_iv(I_mA: np.ndarray, E: np.ndarray):
    """Tafel slope from E vs log10(I): best-R^2 sliding window. Returns
    (slope_mV_per_dec, intercept_V, r2, I_min, I_max, n_pts) or None."""
    mask = I_mA > 0
    I, E = I_mA[mask], E[mask]
    order = np.argsort(I)
    I, E = I[order], E[order]
    x = np.log10(I)
    n = len(x)
    if n < 3:
        return None
    min_pts = min(MIN_WINDOW_PTS, n)
    best = None
    for w in range(n, min_pts - 1, -1):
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


def tafel_fit_fixed(I_mA: np.ndarray, E: np.ndarray):
    """Single linear fit E = a + b*log10(I) over ALL given points — used when
    the Tafel range is set explicitly via TAFEL_I_MIN_MA/TAFEL_I_MAX_MA.
    Returns (slope_mV_per_dec, intercept_V, r2, I_min, I_max, n_pts) or None."""
    mask = I_mA > 0
    I, E = I_mA[mask], E[mask]
    order = np.argsort(I)
    I, E = I[order], E[order]
    if len(I) < 2:
        return None
    x = np.log10(I)
    b, a = np.polyfit(x, E, 1)
    ss_res = float(np.sum((E - (a + b * x)) ** 2))
    ss_tot = float(np.sum((E - E.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return (b * 1000.0, a, r2, I[0], I[-1], len(I))


def tafel_mask(I_mA: np.ndarray) -> np.ndarray:
    """Boolean mask selecting the Tafel fit range set by TAFEL_I_MIN_MA /
    TAFEL_I_MAX_MA (None = no bound, whole curve)."""
    m = np.ones(len(I_mA), dtype=bool)
    if TAFEL_I_MIN_MA is not None:
        m &= I_mA >= TAFEL_I_MIN_MA
    if TAFEL_I_MAX_MA is not None:
        m &= I_mA <= TAFEL_I_MAX_MA
    return m


# ---------------------------------------------------------------------------
# Load + corrections
# ---------------------------------------------------------------------------
df = pd.read_csv(IN_CSV)
df = df[df["Ecell_V"] <= ECELL_MAX].copy()
df["R2"] = df["R2"].fillna(0.0)            # sample 470 has no R2 -> zeros

df = df.sort_values(["Sample", "I_mA"])
df["int_R0_dI"] = 0.0
df["int_R2_dI"] = 0.0
for _s, idx in df.groupby("Sample").groups.items():
    sub = df.loc[idx]
    I = np.concatenate([[0.0], sub["I_mA"].to_numpy() / 1000.0])       # A, prepend I=0
    R0 = np.concatenate([[sub["R0"].iloc[0]], sub["R0"].to_numpy()])
    R2 = np.concatenate([[sub["R2"].iloc[0]], sub["R2"].to_numpy()])
    dI = np.diff(I)
    df.loc[sub.index, "int_R0_dI"] = \
        np.concatenate([[0.0], np.cumsum(0.5 * (R0[1:] + R0[:-1]) * dI)])[1:]
    df.loc[sub.index, "int_R2_dI"] = \
        np.concatenate([[0.0], np.cumsum(0.5 * (R2[1:] + R2[:-1]) * dI)])[1:]

df["E_iR_R0"] = df["Ecell_V"] - df["int_R0_dI"]
df["E_iR_R0_R2"] = df["Ecell_V"] - df["int_R0_dI"] - df["int_R2_dI"]

# Short-circuit correction per sample curve: I_sc = mean of interpolated
# current at Ecell = 1.36 V and 1.40 V; subtracted from the current array.
# (Note: data start at ~1.40 V, so the 1.36 V value clamps to the first point.)
df["I_sc_mA"] = 0.0
for _s, idx in df.groupby("Sample").groups.items():
    sub_e = df.loc[idx].sort_values("Ecell_V")
    i_sc = 0.5 * (float(np.interp(1.36, sub_e["Ecell_V"], sub_e["I_mA"]))
                  + float(np.interp(1.40, sub_e["Ecell_V"], sub_e["I_mA"])))
    df.loc[idx, "I_sc_mA"] = i_sc
df["I_mA_sc"] = df["I_mA"] - df["I_sc_mA"]
for s in sorted(df["Sample"].unique()):
    print(f"  sample {s}: I_sc = {df[df['Sample'] == s]['I_sc_mA'].iloc[0]:.2f} mA")

samples = sorted(df["Sample"].unique())
colors = dict(zip(samples, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
print(f"loaded {IN_CSV}: {len(df)} points, samples {samples}")

# ---------------------------------------------------------------------------
# Tafel slopes: from 1/R1 (y = k*x) and from the R0+R2-corrected IV curve
# ---------------------------------------------------------------------------
tafel_rows = []
invR1_fit = {}
iv_fit = {}
for s in samples:
    sub = df[df["Sample"] == s].sort_values("I_mA")
    x = sub["I_mA_sc"].to_numpy()
    y = (1.0 / sub["R1"]).to_numpy()
    m = tafel_mask(x)
    range_set = TAFEL_I_MIN_MA is not None or TAFEL_I_MAX_MA is not None
    print(f"  sample {s}: Tafel range {x[m].min():.1f}..{x[m].max():.1f} mA "
          f"({int(m.sum())} pts, {'fixed range' if range_set else 'auto window'})")
    k = float(np.sum(x[m] * y[m]) / np.sum(x[m] * x[m]))
    tafel_invR1 = 2.3 / k
    invR1_fit[s] = (k, tafel_invR1)
    if range_set:
        fit = tafel_fit_fixed(x[m], sub["E_iR_R0_R2"].to_numpy()[m])
    else:
        fit = tafel_fit_iv(x[m], sub["E_iR_R0_R2"].to_numpy()[m])
    if fit is None:
        tafel_iv, r2, i_min, i_max, npts, i_ex = np.nan, np.nan, np.nan, np.nan, 0, np.nan
    else:
        tafel_iv, a, r2, i_min, i_max, npts = fit
        iv_fit[s] = fit
        # exchange current from the Tafel fit: current at E = 1.18 V,
        # I = 10^((1.18 - a) / b) with b in V/dec
        b = tafel_iv / 1000.0
        i_ex = 10.0 ** ((1.18 - a) / b) if b != 0 else np.nan
    tafel_rows.append({"sample": s, "tafel_from_1R1_mV_per_dec": round(tafel_invR1, 1),
                       "tafel_from_IV_R0R2_mV_per_dec": round(tafel_iv, 1),
                       "IV_R2": round(r2, 5), "IV_I_min_mA": round(i_min, 2),
                       "IV_I_max_mA": round(i_max, 2), "IV_n_points": npts,
                       "I_at_1.18V_mA": float(i_ex)})
    print(f"  sample {s}: 1/R1 -> 2.3/k = {tafel_invR1:6.1f} mV/dec | "
          f"IV(R0+R2) -> {tafel_iv:6.1f} mV/dec (R2={r2:.5f}) | "
          f"I(1.18 V) = {i_ex:.4g} mA")

tafel = pd.DataFrame(tafel_rows)
tafel_path = os.path.join(OUT_DIR, "Tafel_slopes_Day9_PEIS_20_sccm_H2.csv")
tafel.to_csv(tafel_path, index=False)
print(f"  -> saved {tafel_path}")

# ---------------------------------------------------------------------------
# C1 and R0 vs current (log I) and vs Ecell
# ---------------------------------------------------------------------------
for param in ["C1", "R0"]:
    for xcol, xlab, logx, suffix in [("I_mA", "I − I_sc / mA (log scale)", True, "I"),
                                     ("Ecell_V", "Ecell / V", False, "Ecell")]:
        fig, ax = plt.subplots(figsize=(8, 6))
        for s in samples:
            sub = df[df["Sample"] == s].sort_values(xcol)
            if logx:
                sub = sub[sub["I_mA_sc"] > 0]
                ax.semilogx(sub["I_mA_sc"], sub[param], "o-", ms=4, lw=1,
                            color=colors[s], label=f"sample {s}")
            else:
                ax.plot(sub["Ecell_V"], sub[param], "o-", ms=4, lw=1,
                        color=colors[s], label=f"sample {s}")
        ax.set_xlabel(xlab)
        ax.set_ylabel(param)
        ax.set_title(f"{param} vs {xcol} (Ecell ≤ {ECELL_MAX} V)")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend()
        fig.tight_layout()
        out_png = os.path.join(OUT_DIR, f"{param}_vs_{suffix}.png")
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        print(f"  -> saved {out_png}")

# ---------------------------------------------------------------------------
# IV curves: uncorrected / R0 / R0+R2 corrected, Tafel slope from IV in legend
# ---------------------------------------------------------------------------
panels = [("Ecell_V", "Ecell (uncorrected) / V"),
          ("E_iR_R0", "Ecell − ∫R0 dI / V"),
          ("E_iR_R0_R2", "Ecell − ∫(R0+R2) dI / V")]
fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)
for s in samples:
    sub = df[df["Sample"] == s].sort_values("I_mA")
    label = f"sample {s}"
    if s in iv_fit:
        label += f"  (Tafel {iv_fit[s][0]:.0f} mV/dec)"
    for ax, (col, _ylab) in zip(axes, panels):
        ax.plot(sub["I_mA_sc"], sub[col], "o-", ms=4, lw=1, color=colors[s], label=label)
for ax, (_col, ylab) in zip(axes, panels):
    ax.set_ylabel(ylab)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_title(f"Day9 PEIS 20 sccm H2 – IV curves (Ecell ≤ {ECELL_MAX} V); "
                  f"Tafel from R0+R2-corrected curve")
axes[-1].set_xlabel("I − I_sc / mA")
fig.tight_layout()
out_png = os.path.join(OUT_DIR, "IV_curves_corrected_comparison.png")
fig.savefig(out_png, dpi=200)
plt.close(fig)
print(f"  -> saved {out_png}")

# ---------------------------------------------------------------------------
# 1/R1 vs I (linear x), y = k*x fit, 2.3/k in legend
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
for s in samples:
    sub = df[df["Sample"] == s].sort_values("I_mA")
    sub = sub[sub["I_mA_sc"] > 0]
    x = sub["I_mA_sc"].to_numpy()
    y = (1.0 / sub["R1"]).to_numpy()
    k, tafel_invR1 = invR1_fit[s]
    ax.plot(x, k * x, "-", lw=1.5, alpha=0.6, color=colors[s])
    ax.plot(x, y, "o", ms=4, color=colors[s],
            label=f"sample {s}  (2.3/k = {tafel_invR1:.1f} mV/dec)")
ax.set_xlabel("I − I_sc / mA")
ax.set_ylabel("1/R1 / 1/ohm")
ax.set_title("1/R1 vs I, fit y = k·x (Tafel slope 2.3/k in legend)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out_png = os.path.join(OUT_DIR, "invR1_vs_I.png")
fig.savefig(out_png, dpi=200)
plt.close(fig)
print(f"  -> saved {out_png}")

# ---------------------------------------------------------------------------
# Tafel fit of the R0+R2-corrected IV curves on a log current axis
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
for s in samples:
    sub = df[df["Sample"] == s].sort_values("I_mA")
    sub = sub[sub["I_mA_sc"] > 0]
    ax.semilogx(sub["I_mA_sc"], sub["E_iR_R0_R2"], "o", ms=4, color=colors[s])
    if s in iv_fit:
        slope, a, r2, i_min, i_max, _n = iv_fit[s]
        xf = np.logspace(np.log10(i_min), np.log10(i_max), 50)
        ax.semilogx(xf, a + (slope / 1000.0) * np.log10(xf), "-", lw=1.5,
                    color=colors[s],
                    label=f"sample {s}: {slope:.1f} mV/dec "
                          f"(R²={r2:.4f}, {i_min:.0f}–{i_max:.0f} mA)")
        i_ex = 10.0 ** ((1.18 - a) / (slope / 1000.0))
        ax.plot([i_ex], [1.18], "*", ms=12, color=colors[s])
    else:
        ax.plot([], [], color=colors[s], label=f"sample {s}")
ax.axhline(1.18, ls=":", lw=1, color="gray")
ax.set_xlabel("I − I_sc / mA (log scale)")
ax.set_ylabel("Ecell − ∫(R0+R2) dI / V")
ax.set_title("Tafel fit of R0+R2-corrected IV curves (E vs log I)")
ax.grid(True, alpha=0.3, which="both")
ax.legend(fontsize=8)
fig.tight_layout()
out_png = os.path.join(OUT_DIR, "Tafel_fit_IV_R0R2_logI.png")
fig.savefig(out_png, dpi=200)
plt.close(fig)
print(f"  -> saved {out_png}")

print("Done.")
