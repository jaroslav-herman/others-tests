"""
Plot the pressure-cutoff TRGEIS procedure of the 467_III cathode-etching
series (New Station VII, "TRGEIS H2 O2" folder): the electrolyzer runs until
the H2/O2 pressure reaches the cutoff (~20), then sits at OCV until the
pressure falls back, repeated at different EIS frequencies ("Tech").

Inputs (tab-separated EC-Lab / station exports in --data-dir):
  ...PEIS.txt : time/s, Ewe/V, Ece/V, I/mA, freq/Hz, impedances, Loop, Tech,
                startTime/s. "Tech" = frequency step (0..7); "time/s" resets
                every Loop, "startTime/s" is the loop offset within the Tech.
  ...OCV.txt  : time/s, Ewe/V, Ece/V, Tech, Loop, startTime/s (OCV segments).
  ...MFC.txt  : t_event/s, timestamp, setpoint, mass_flow, volumetric_flow,
                pressure, temperature, gas. "t_event/s" resets per logged
                segment (block); "timestamp" is absolute ISO-8601 with UTC
                offset and is used as the master clock. Pressure is only
                logged here, not in the PEIS/OCV files.

Outputs (written to --out-dir):
  pressure_vs_time.png            pressure vs absolute elapsed time; each
                                  logged segment is split at its pressure
                                  maximum into the pressurizing (PEIS, solid)
                                  and OCV (dashed) part, colored by segment
                                  number with a rainbow colormap.
  peis_current_vs_time_by_tech.png  PEIS current vs time, one rainbow color
                                  per Tech (ordered Tech 0..N on a cumulative
                                  time axis).
  ocv_Ewe_vs_time_by_tech.png     OCV Ewe vs time, one rainbow color per Tech.

Usage:
  python plot_pressure_cutoff_467_III.py [--data-dir DIR] [--out-dir DIR]

Defaults: data-dir = the 467_III "New Station VII/TRGEIS H2 O2" network
folder of the 20261217_024522 run, out-dir = "TRPEIS paper\\pressure-cut-off".
"""

import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_DATA_DIR = (
    r"\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min"
    r"\New Station VII\TRGEIS H2 O2"
)
DEFAULT_STEM = "tr_peis_pressure_cutoff_A_s_20261217_024522"
DEFAULT_OUT_DIR = (
    r"C:\Users\Herman\OneDrive - Univerzita Karlova\TRPEIS paper\pressure-cut-off"
)


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def rainbow_colors(n):
    cmap = plt.get_cmap("rainbow")
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def split_blocks(df, tcol="t_event/s"):
    """Split the MFC log into segments where t_event/s resets (decreases)."""
    t = df[tcol].to_numpy()
    starts = np.concatenate(([0], np.nonzero(np.diff(t) < 0)[0] + 1))
    return [df.iloc[a:b] for a, b in zip(starts, list(starts[1:]) + [len(df)])]


def parse_timestamp(s):
    return datetime.fromisoformat(s)


def plot_pressure(mfc, out_dir):
    blocks = split_blocks(mfc)
    t0 = parse_timestamp(mfc["timestamp"].iloc[0])
    colors = rainbow_colors(len(blocks))
    fig, ax = plt.subplots(figsize=(11, 6))
    for k, blk in enumerate(blocks):
        ts = blk["timestamp"].map(parse_timestamp)
        elapsed = (ts - t0).map(lambda d: d.total_seconds()).to_numpy()
        p = blk["pressure"].to_numpy()
        imax = int(np.argmax(p))
        # pressurizing part (up to pressure maximum) = PEIS/running phase
        ax.plot(elapsed[: imax + 1], p[: imax + 1], color=colors[k], lw=1.6,
                label=f"segment {k} (PEIS)" if k == 0 else None)
        # decaying part = OCV phase
        ax.plot(elapsed[imax:], p[imax:], color=colors[k], lw=1.6, ls="--",
                label=f"segment {k} (OCV)" if k == 0 else None)
    # legend proxies for line style
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="gray", lw=1.6, label="pressurizing (PEIS)"),
        Line2D([0], [0], color="gray", lw=1.6, ls="--", label="OCV decay"),
    ]
    sm = plt.cm.ScalarMappable(cmap="rainbow",
                               norm=plt.Normalize(0, len(blocks) - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("logged segment # (chronological)")
    ax.legend(handles=handles, loc="lower right")
    ax.set_xlabel("time since first logged sample / s")
    ax.set_ylabel("pressure / bar")
    ax.set_title("Pressure cutoff cycles (O2 side, MFC log)\n"
                 "solid = pressurizing/PEIS, dashed = OCV")
    fig.tight_layout()
    path = os.path.join(out_dir, "pressure_vs_time.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_peis_current(peis, out_dir):
    techs = sorted(peis["Tech"].unique())
    colors = rainbow_colors(len(techs))
    # cumulative time axis ordered by Tech number
    offsets = {}
    offset = 0.0
    for tech in techs:
        sub = peis[peis["Tech"] == tech]
        t = sub["startTime/s"] + sub["time/s"]
        offsets[tech] = (offset, t.max())
        offset += t.max() + 1.0
    fig, ax = plt.subplots(figsize=(11, 6))
    for tech, c in zip(techs, colors):
        sub = peis[peis["Tech"] == tech]
        t = offsets[tech][0] + sub["startTime/s"] + sub["time/s"]
        ax.scatter(t, sub["I/mA"], s=8, color=c,
                   label=f"Tech {tech} ({sub['freq/Hz'].iloc[0]:.4g} Hz)")
    ax.set_xlabel("time / s (cumulative, ordered by Tech)")
    ax.set_ylabel("I / mA")
    ax.set_title("PEIS current vs time by Tech")
    ax.legend(title="Tech (frequency)", fontsize=8, loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, "peis_current_vs_time_by_tech.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_ocv(ocv, out_dir):
    techs = sorted(ocv["Tech"].unique())
    colors = rainbow_colors(len(techs))
    fig, ax = plt.subplots(figsize=(11, 6))
    for tech, c in zip(techs, colors):
        sub = ocv[ocv["Tech"] == tech]
        ax.plot(sub["time/s"], sub["Ewe/V"], color=c, lw=1.2,
                label=f"Tech {tech}")
    ax.set_xlabel("time / s (within Tech segment)")
    ax.set_ylabel("Ewe / V")
    ax.set_title("OCV segment: cathode potential vs time by Tech")
    ax.legend(title="Tech", loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, "ocv_Ewe_vs_time_by_tech.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--stem", default=DEFAULT_STEM)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    peis = read_tsv(os.path.join(args.data_dir, args.stem + "PEIS.txt"))
    ocv = read_tsv(os.path.join(args.data_dir, args.stem + "OCV.txt"))
    mfc = read_tsv(os.path.join(args.data_dir, args.stem + "MFC.txt"))

    outputs = [
        plot_pressure(mfc, args.out_dir),
        plot_peis_current(peis, args.out_dir),
        plot_ocv(ocv, args.out_dir),
    ]
    for o in outputs:
        print(o)


if __name__ == "__main__":
    main()
