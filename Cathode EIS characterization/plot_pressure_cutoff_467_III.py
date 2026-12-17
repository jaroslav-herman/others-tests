"""
Plot the pressure-cutoff TRGEIS procedure of the 467_III cathode-etching
series (New Station VII, "TRGEIS H2 O2" folder): at each EIS frequency
("Tech") the electrolyzer runs at 1.65 V until the O2 pressure reaches the
20 psi cutoff, then sits at OCV until the pressure falls below 19 psi, then
the next Tech starts.

Inputs (tab-separated exports in --data-dir):
  ...PEIS.txt : time/s, Ewe/V, Ece/V, I/mA, freq/Hz, impedances, Loop, Tech,
                startTime/s. "Tech" = frequency step (order of
                frequency_order_hz in the parameters JSON) and may repeat.
                Individual cycles are split on the Loop column: a new cycle
                begins wherever Loop resets to 0 (Loop < previous Loop) or
                Tech changes. "time/s" resets every Loop, so time from the
                start of a cycle = startTime/s + time/s.
  ...OCV.txt  : time/s, Ewe/V, Ece/V, Tech, Loop, startTime/s (OCV segments,
                time/s counts from the start of the segment). Cycles are
                split the same way (Loop reset / Tech change).
  ...MFC.txt  : t_event/s, timestamp, setpoint, mass_flow, volumetric_flow,
                pressure (psi), temperature, gas. Pressure is only logged
                here. Rows are sorted by "timestamp" (absolute ISO-8601) to
                build one master timeline; phases are segmented at the
                20 psi (PEIS->OCV) and 19 psi (OCV->PEIS) crossings.
                Phase k (chronological) is labeled "cycle k"; the pressure
                log defines all cutoff cycles (11 PEIS + 10 OCV phases),
                while the PEIS/OCV files contain spectra for fewer cycles.

Outputs (written to --out-dir):
  pressure_peis_vs_cycle_start.png  pressure during the PEIS (pressurizing)
                                    phase vs time from the start of each
                                    cycle, rainbow color per cycle.
  pressure_ocv_vs_cycle_start.png   pressure during the OCV (decay) phase vs
                                    time from the start of each cycle.
  peis_current_vs_cycle_start.png   PEIS current vs time from the start of
                                    each cycle (startTime/s + time/s),
                                    one rainbow color per cycle.
  peis_current_vs_pressure.png      PEIS current vs pressure, one rainbow
                                    color per cycle. Pressure (MFC log) is
                                    linearly interpolated onto each cycle's
                                    time points; cycle k is matched to the
                                    k-th PEIS pressure phase (chronological).
  ocv_Ewe_vs_time_by_cycle.png      OCV Ewe vs time from the start of each
                                    cycle, one rainbow color per cycle.

Usage:
  python plot_pressure_cutoff_467_III.py [--data-dir DIR] [--out-dir DIR]

Defaults: data-dir = the 467_III "New Station VII/TRGEIS H2 O2" network
folder of the 20261217_024522 run, out-dir = "TRPEIS paper\\pressure-cut-off".
"""

import argparse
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
P_HIGH = 20.0  # psi, PEIS -> OCV cutoff
P_LOW = 19.0   # psi, OCV -> PEIS release


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def rainbow_colors(n):
    cmap = plt.get_cmap("rainbow")
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def add_cycle_column(df):
    """Assign a cycle index: a new cycle begins wherever Loop resets to 0
    (Loop < previous Loop) or the Tech changes."""
    cycles = []
    prev_loop = None
    prev_tech = None
    for _, r in df.iterrows():
        loop = int(r["Loop"])
        tech = int(r["Tech"])
        if prev_loop is None or loop < prev_loop or tech != prev_tech:
            cycles.append(len(cycles))
        else:
            cycles.append(cycles[-1])
        prev_loop = loop
        prev_tech = tech
    df = df.copy()
    df["cycle"] = cycles
    return df


def mfc_phases(mfc):
    """Sort the MFC log by absolute timestamp and split into PEIS/OCV phases
    at the pressure cutoff crossings. Returns a list of dicts with keys
    phase ('PEIS'/'OCV'), t (s since phase start), p (psi)."""
    df = mfc.copy()
    df["abs"] = df["timestamp"].map(lambda s: datetime.fromisoformat(s).timestamp())
    df = df.sort_values("abs").reset_index(drop=True)
    phases = []
    cur = None
    for _, r in df.iterrows():
        if cur is None:
            cur = {"phase": "OCV" if r["pressure"] >= P_HIGH else "PEIS",
                   "t0": r["abs"], "rows": []}
            phases.append(cur)
        cur["rows"].append((r["abs"] - cur["t0"], r["pressure"]))
        if cur["phase"] == "PEIS" and r["pressure"] >= P_HIGH:
            cur = {"phase": "OCV", "t0": r["abs"], "rows": []}
            phases.append(cur)
            cur["rows"].append((0.0, r["pressure"]))
        elif cur["phase"] == "OCV" and r["pressure"] <= P_LOW:
            cur = {"phase": "PEIS", "t0": r["abs"], "rows": []}
            phases.append(cur)
            cur["rows"].append((0.0, r["pressure"]))
    return [{"phase": p["phase"],
             "t": np.array([x for x, _ in p["rows"]]),
             "p": np.array([y for _, y in p["rows"]])} for p in phases]


def plot_pressure_phases(phases, phase_name, fname, title, out_dir):
    sel = [p for p in phases if p["phase"] == phase_name]
    colors = rainbow_colors(len(sel))
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, (ph, c) in enumerate(zip(sel, colors)):
        ax.plot(ph["t"], ph["p"], color=c, lw=1.4, label=f"cycle {k}")
    ax.set_xlabel("time from start of cycle / s")
    ax.set_ylabel("pressure / psi")
    ax.set_title(f"{title}\n({len(sel)} cycles)")
    ax.legend(title="cycle (chronological)", fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_peis_current(peis, out_dir):
    df = add_cycle_column(peis)
    cycles = sorted(df["cycle"].unique())
    colors = rainbow_colors(len(cycles))
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, c in zip(cycles, colors):
        sub = df[df["cycle"] == k]
        t = sub["startTime/s"] + sub["time/s"]  # time from start of this cycle
        tech = int(sub["Tech"].iloc[0])
        ax.plot(t, sub["I/mA"], color=c,
                   label=f"cycle {k} (Tech {tech}, {sub['freq/Hz'].iloc[0]:.4g} Hz)")
    ax.set_xlabel("time from start of cycle / s")
    ax.set_ylabel("I / mA")
    ax.set_title(f"PEIS current vs time from start of cycle\n({len(cycles)} cycles in PEIS file)")
    ax.legend(title="cycle (Tech, frequency)", fontsize=8, loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, "peis_current_vs_cycle_start.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_peis_current_vs_pressure(peis, phases, out_dir):
    """PEIS current vs pressure. Each PEIS cycle (split on Loop reset) is
    matched to the chronologically k-th PEIS pressure phase from the MFC
    log; pressure is linearly interpolated onto the cycle's time points
    (startTime/s + time/s)."""
    df = add_cycle_column(peis)
    peis_phases = [p for p in phases if p["phase"] == "PEIS"]
    cycles = sorted(df["cycle"].unique())
    colors = rainbow_colors(len(cycles))
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, c in zip(cycles, colors):
        sub = df[df["cycle"] == k]
        if k >= len(peis_phases):
            continue
        ph = peis_phases[k]
        t = sub["startTime/s"] + sub["time/s"]
        p = np.interp(t, ph["t"], ph["p"])
        tech = int(sub["Tech"].iloc[0])
        ax.scatter(p, sub["I/mA"], s=8, color=c,
                   label=f"cycle {k} (Tech {tech}, {sub['freq/Hz'].iloc[0]:.4g} Hz)")
    ax.set_xlabel("pressure / psi")
    ax.set_ylabel("I / mA")
    ax.set_title(f"PEIS current vs pressure (per cycle, {len(cycles)} cycles)")
    ax.legend(title="cycle (Tech, frequency)", fontsize=8, loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, "peis_current_vs_pressure.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_ocv(ocv, out_dir):
    df = add_cycle_column(ocv)
    cycles = sorted(df["cycle"].unique())
    colors = rainbow_colors(len(cycles))
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, c in zip(cycles, colors):
        sub = df[df["cycle"] == k]
        tech = int(sub["Tech"].iloc[0])
        ax.plot(sub["time/s"], sub["Ewe/V"], color=c, lw=1.2,
                label=f"cycle {k} (Tech {tech})")
    ax.set_xlabel("time from start of cycle / s")
    ax.set_ylabel("Ewe / V")
    ax.set_title(f"OCV segment: cathode potential vs time from start of cycle\n({len(cycles)} cycles in OCV file)")
    ax.legend(title="cycle (Tech)", loc="best")
    fig.tight_layout()
    path = os.path.join(out_dir, "ocv_Ewe_vs_time_by_cycle.png")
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

    phases = mfc_phases(mfc)
    outputs = [
        plot_pressure_phases(phases, "PEIS", "pressure_peis_vs_cycle_start.png",
                             "Pressure during PEIS phase vs time from start of cycle",
                             args.out_dir),
        plot_pressure_phases(phases, "OCV", "pressure_ocv_vs_cycle_start.png",
                             "Pressure during OCV phase vs time from start of cycle",
                             args.out_dir),
        plot_peis_current(peis, args.out_dir),
        plot_peis_current_vs_pressure(peis, phases, args.out_dir),
        plot_ocv(ocv, args.out_dir),
    ]
    for o in outputs:
        print(o)


if __name__ == "__main__":
    main()
