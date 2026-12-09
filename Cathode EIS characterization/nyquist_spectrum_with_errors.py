r"""Nyquist plot of a single TR-PEIS spectrum with a smooth continuous confidence area.

Reads the reconstructed spectra-with-errors CSVs produced for the
trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS datasets (techs_41_100 and
skip100 variants), selects the spectrum at TARGET_TIME_S (default 20 s into
the OCV gap) and plots -Im(Z) vs Re(Z) as a line with markers, wrapped in one
smooth shaded confidence tube built from the "err Re(Z)/Ohm" /
"err -Im(Z)/Ohm" columns (std across the retained techs). The tube boundary is
Gaussian-smoothed along the curve and spline-interpolated so the area looks
continuous. Saves one PNG per dataset next to the dataset folder.

Run with the project venv:
  C:\Users\Herman\Python\others-tests\.venv\Scripts\python.exe nyquist_spectrum_with_errors.py
  (optional args: --time 20.0 --mode smooth --dataset all|techs_41_100|skip100)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import splprep, splev

# --- inputs -----------------------------------------------------------------
PAPER_GRAPHS = (
    r"C:\Users\Herman\OneDrive - Univerzita Karlova\TRPEIS paper\Review"
    r"\Paper graphs"
)
DATASET_DIRS = {
    "techs_41_100": os.path.join(
        PAPER_GRAPHS, "trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_techs_41_100"
    ),
    "skip100": os.path.join(
        PAPER_GRAPHS, "trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_skip100"
    ),
}

INTERP_MODE = "smooth"  # "smooth" or "linear"
TARGET_TIME_S = 20.0    # spectrum to show (s into the OCV gap)
TIME_TOL_S = 0.05       # tolerance when matching the time column
SIGMA = 2.0             # half-width of the shaded band, in units of the std columns
BAND_SMOOTH_SIGMA = 1.5  # Gaussian smoothing of tube width along the curve (points)

# frequencies to annotate on the plot (Hz)
ANNOTATE_FREQS = [15882.8, 1001.6, 100.16, 10.016, 2.5169]


def data_csv(dataset_dir: str, mode: str) -> str:
    stem = "trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS"
    return os.path.join(
        dataset_dir, "interpolation_comparison", mode,
        f"{stem}_{mode}_reconstructed_spectra_with_errors.csv",
    )


def smooth_band_polygon(band_x, band_y, n_out: int = 600):
    """Spline-smooth a closed polygon boundary and resample it densely."""
    bx = np.append(band_x, band_x[0])
    by = np.append(band_y, band_y[0])
    tck, _ = splprep([bx, by], s=len(bx) * 1e-6, k=3)
    u = np.linspace(0, 1, n_out)
    sx, sy = splev(u, tck)
    return sx, sy


def plot_dataset(name: str, dataset_dir: str, time_s: float, mode: str) -> str:
    csv_path = data_csv(dataset_dir, mode)
    df = pd.read_csv(csv_path)

    sel = df.loc[(df["time/s"] - time_s).abs() <= TIME_TOL_S].copy()
    if sel.empty:
        raise SystemExit(f"No rows near t = {time_s} s in {csv_path}")
    # one spectrum: high frequency first (left side of the Nyquist plot)
    sel = sel.sort_values("freq/Hz", ascending=False).reset_index(drop=True)

    x = sel["Re(Z)/Ohm"].to_numpy()
    y = sel["-Im(Z)/Ohm"].to_numpy()
    xerr = sel["err Re(Z)/Ohm"].to_numpy()
    yerr = sel["err -Im(Z)/Ohm"].to_numpy()
    freq = sel["freq/Hz"].to_numpy()

    print(f"[{name}] spectrum at t = {sel['time/s'].iloc[0]:.1f} s "
          f"({len(sel)} frequencies, n_techs {sel['n_techs'].min()}-{sel['n_techs'].max()})")

    # continuous confidence tube: offset the spectrum along its local normal by
    # r_i = SIGMA * sqrt(xerr^2 + yerr^2); width and normals are Gaussian-smoothed
    # along the curve so the area is continuous, then the boundary is spline-smoothed
    n = len(x)
    radius = SIGMA * np.sqrt(xerr**2 + yerr**2)
    radius = gaussian_filter1d(radius, BAND_SMOOTH_SIGMA, mode="nearest")
    nx = np.zeros(n)
    ny = np.zeros(n)
    for i in range(n):
        dx = x[min(i + 1, n - 1)] - x[max(i - 1, 0)]
        dy = y[min(i + 1, n - 1)] - y[max(i - 1, 0)]
        norm = np.hypot(dx, dy) or 1.0
        nx[i] = -dy / norm
        ny[i] = dx / norm
    nx = gaussian_filter1d(nx, BAND_SMOOTH_SIGMA, mode="nearest")
    ny = gaussian_filter1d(ny, BAND_SMOOTH_SIGMA, mode="nearest")
    norm = np.hypot(nx, ny)
    norm[norm == 0] = 1.0
    nx, ny = nx / norm, ny / norm

    band_x = np.concatenate([x + radius * nx, (x - radius * nx)[::-1]])
    band_y = np.concatenate([y + radius * ny, (y - radius * ny)[::-1]])
    band_x, band_y = smooth_band_polygon(band_x, band_y)

    out_png = os.path.join(
        dataset_dir,
        f"trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_{name}"
        f"_nyquist_spectrum_t{int(time_s)}s_confidence_band_{mode}.png",
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.fill(band_x, band_y, color="tab:blue", alpha=0.25, zorder=1,
            edgecolor="none", label=f"±{SIGMA:g}σ confidence area ({name})")
    ax.plot(x, y, "o-", color="tab:blue", markersize=5, zorder=2,
            label=f"mean spectrum, t = {time_s:.0f} s")

    # annotate selected frequencies
    for f_target in ANNOTATE_FREQS:
        idx = int(np.argmin(np.abs(freq - f_target)))
        ax.annotate(f"{freq[idx]:.4g} Hz", (x[idx], y[idx]),
                    textcoords="offset points", xytext=(8, -10), fontsize=8)

    ax.set_xlabel("Re(Z) / Ohm")
    ax.set_ylabel("-Im(Z) / Ohm")
    ax.set_title(
        "Nyquist spectrum at t = {:.0f} s with continuous ±{:.0f}σ confidence area\n"
        "(trpeis at 1.46 V, 45 s + 180 s OCV, 400 p, 10 fpd, {}, {} interp)".format(
            time_s, SIGMA, name, mode
        )
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[{name}] saved plot to {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=TARGET_TIME_S,
                        help="spectrum time in s (default 20)")
    parser.add_argument("--mode", default=INTERP_MODE, choices=["smooth", "linear"])
    parser.add_argument("--dataset", default="all",
                        choices=["all", "techs_41_100", "skip100"])
    args = parser.parse_args()

    names = list(DATASET_DIRS) if args.dataset == "all" else [args.dataset]
    for name in names:
        plot_dataset(name, DATASET_DIRS[name], args.time, args.mode)


if __name__ == "__main__":
    main()
