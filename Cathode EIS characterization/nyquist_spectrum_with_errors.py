r"""Nyquist plot of a single TR-PEIS spectrum with confidence intervals (error bars).

Reads the reconstructed spectra-with-errors CSV produced for the
trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_techs_41_100 dataset,
selects the spectrum at TARGET_TIME_S (default 20 s into the OCV gap) and
plots -Im(Z) vs Re(Z) as markers connected by a line, with x/y error bars
from the "err Re(Z)/Ohm" / "err -Im(Z)/Ohm" columns (std across the
retained techs 41-100). Saves the PNG next to the dataset folder.

Run with the project venv:
  C:\Users\Herman\Python\others-tests\.venv\Scripts\python.exe nyquist_spectrum_with_errors.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# --- inputs -----------------------------------------------------------------
DATASET_DIR = (
    r"C:\Users\Herman\OneDrive - Univerzita Karlova\TRPEIS paper\Review"
    r"\Paper graphs\trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_techs_41_100"
)
INTERP_MODE = "smooth"  # "smooth" or "linear"
DATA_CSV = os.path.join(
    DATASET_DIR,
    "interpolation_comparison",
    INTERP_MODE,
    "trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_"
    + INTERP_MODE
    + "_reconstructed_spectra_with_errors.csv",
)

TARGET_TIME_S = 20.0   # spectrum to show (s into the OCV gap)
TIME_TOL_S = 0.05      # tolerance when matching the time column

OUT_PNG = os.path.join(
    DATASET_DIR,
    "trpeis_at_1_46V_for_45s_and_180s_OCV_400p_10fpd_PEIS_techs_41_100"
    f"_nyquist_spectrum_t{int(TARGET_TIME_S)}s_with_errors_{INTERP_MODE}.png",
)

# frequencies to annotate on the plot (Hz)
ANNOTATE_FREQS = [15882.8, 1001.6, 100.16, 10.016, 2.5169]


def main() -> None:
    df = pd.read_csv(DATA_CSV)

    sel = df.loc[(df["time/s"] - TARGET_TIME_S).abs() <= TIME_TOL_S].copy()
    if sel.empty:
        raise SystemExit(f"No rows near t = {TARGET_TIME_S} s in {DATA_CSV}")
    # one spectrum: high frequency first (left side of the Nyquist plot)
    sel = sel.sort_values("freq/Hz", ascending=False).reset_index(drop=True)

    x = sel["Re(Z)/Ohm"].to_numpy()
    y = sel["-Im(Z)/Ohm"].to_numpy()
    xerr = sel["err Re(Z)/Ohm"].to_numpy()
    yerr = sel["err -Im(Z)/Ohm"].to_numpy()
    freq = sel["freq/Hz"].to_numpy()

    print(f"Spectrum at t = {sel['time/s'].iloc[0]:.1f} s "
          f"({len(sel)} frequencies, n_techs {sel['n_techs'].min()}-{sel['n_techs'].max()})")
    print(sel[["freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm",
               "err Re(Z)/Ohm", "err -Im(Z)/Ohm", "n_techs"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.errorbar(
        x, y,
        xerr=xerr, yerr=yerr,
        fmt="o-", color="tab:blue", ecolor="tab:red",
        elinewidth=1.2, capsize=3, markersize=5,
        label=f"mean spectrum ± std (techs 41–100), t = {TARGET_TIME_S:.0f} s",
    )

    # annotate selected frequencies
    for f_target in ANNOTATE_FREQS:
        idx = (abs(freq - f_target)).argmin()
        ax.annotate(
            f"{freq[idx]:.4g} Hz",
            (x[idx], y[idx]),
            textcoords="offset points", xytext=(8, -10), fontsize=8,
        )

    ax.set_xlabel("Re(Z) / Ohm")
    ax.set_ylabel("-Im(Z) / Ohm")
    ax.set_title(
        "Nyquist spectrum at t = {:.0f} s with confidence intervals\n"
        "(trpeis at 1.46 V, 45 s + 180 s OCV, 400 p, 10 fpd, techs 41–100, {} interp)".format(
            TARGET_TIME_S, INTERP_MODE
        )
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved plot to {OUT_PNG}")


if __name__ == "__main__":
    main()
