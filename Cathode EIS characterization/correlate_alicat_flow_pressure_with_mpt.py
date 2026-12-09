"""
Correlate the Alicat H2 flow/pressure log (Alicat_log.csv) with EC-Lab .mpt
electrochemistry exports on absolute acquisition time, for the 467_III
cathode-etching "T series, 16 psi H2" measurements (New station).

Time bases:
  - Alicat_log.csv : ISO-8601 timestamps with explicit UTC offset
    (e.g. 2026-12-09T10:52:22.198+01:00); columns: timestamp,
    pressure_setpoint, mass_flow, volumetric_flow, pressure, temperature, gas.
  - .mpt (EC-Lab ASCII export) : "Acquisition started on : 12/09/2026
    12:30:24.930" is the LOCAL time of the EC computer (CET, UTC+1 in
    December); each data row carries elapsed "time/s".
    Absolute time of a row = acquisition start + time/s.
  The naive EC-Lab start is localized with the UTC offset found in the CSV
  timestamps (override with --tz-offset-hours); --time-offset-seconds adds a
  constant clock-skew correction to the EC times (default 0).

For every .mpt row, the Alicat pressure / volumetric_flow / mass_flow /
temperature are linearly interpolated at the row's absolute time (empty
outside the logged range). Main interest: electrochemistry current <I>/mA
versus H2 flow and pressure.

Outputs (written to --out-dir):
  <mpt_stem>_correlated.csv   per-file merged time series
  all_mpt_correlated.csv      all .mpt files concatenated (column "file")
  correlation_summary.csv     Pearson/Spearman correlations of current vs
                              flow/pressure, per file and overall
  <mpt_stem>_timeseries.png   current + flow/pressure vs time (if matplotlib)
  <mpt_stem>_I_vs_flow.png    scatter of current vs volumetric flow (ditto)

Usage:
  python correlate_alicat_flow_pressure_with_mpt.py [data_dir]
      [--alicat Alicat_log.csv] [--mpt-glob "*.mpt"] [--out-dir DIR]
      [--tz-offset-hours H] [--time-offset-seconds S] [--no-plots]

Defaults: data_dir = the 467_III "T series, 16 psi H2" network folder,
out-dir = "katodovy oblouk\\python code\\467_III_Tseries_Alicat_correlation".
"""

import argparse
import glob
import os
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = (
    r"\\ELECTROLYZER\PEM-WE_measurements\2026\467_III_cathode_etching_series_20min"
    r"\New station\T series, 16 psi H2"
)
DEFAULT_OUT_DIR = (
    r"C:\Users\Herman\OneDrive - Univerzita Karlova\katodovy oblouk"
    r"\python code\467_III_Tseries_Alicat_correlation"
)

# EC-Lab local-time fallback if the CSV timestamps carry no UTC offset (CET).
FALLBACK_TZ_OFFSET_HOURS = 1.0


def parse_ec_start(line):
    """Parse 'Acquisition started on : 12/09/2026 12:30:24.930' -> naive datetime."""
    s = line.split(":", 1)[1].strip()
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S",
                "%d/%m/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S",
                "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"unparseable 'Acquisition started on' value: {s!r}")


def read_mpt(path):
    """Read one EC-Lab ASCII .mpt file.

    Returns (start_naive_local, DataFrame of the data rows with the original
    tab-separated column names such as 'time/s', '<Ewe>/V', '<I>/mA').
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    nb_header = None
    start_naive = None
    for ln in lines:
        m = re.match(r"Nb header lines\s*:\s*(\d+)", ln)
        if m:
            nb_header = int(m.group(1))
        if "Acquisition started on" in ln:
            start_naive = parse_ec_start(ln)
    if start_naive is None:
        raise ValueError(f"{path}: no 'Acquisition started on' line found")

    # The column-header line is the last header line (contains 'time/s').
    search_upto = (nb_header + 1) if nb_header else len(lines)
    col_idx = next(i for i, ln in enumerate(lines[:search_upto]) if "time/s" in ln)

    # latin-1: EC-Lab writes µ, ² etc. as single bytes in the header
    df = pd.read_csv(path, sep="\t", skiprows=col_idx, engine="python",
                     encoding="latin-1")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return start_naive, df


def read_alicat(path):
    """Read Alicat_log.csv -> DataFrame with tz-aware 'timestamp' and the offset."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    first_offset = df["timestamp"].iloc[0].utcoffset()
    return df, first_offset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", nargs="?", default=DEFAULT_DATA_DIR,
                    help="folder with Alicat_log.csv and the .mpt files")
    ap.add_argument("--alicat", default="Alicat_log.csv", help="Alicat log file name")
    ap.add_argument("--mpt-glob", default="*.mpt", help="glob for .mpt files in data_dir")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="output folder")
    ap.add_argument("--tz-offset-hours", type=float, default=None,
                    help="UTC offset of the EC computer clock (default: infer from CSV)")
    ap.add_argument("--time-offset-seconds", type=float, default=0.0,
                    help="constant clock-skew correction added to EC absolute times")
    ap.add_argument("--no-plots", action="store_true", help="skip PNG plots")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    alicat_path = os.path.join(args.data_dir, args.alicat)
    mpt_paths = sorted(glob.glob(os.path.join(args.data_dir, args.mpt_glob)))
    if not mpt_paths:
        raise SystemExit(f"no .mpt files matching {args.mpt_glob!r} in {args.data_dir}")

    alicat, csv_offset = read_alicat(alicat_path)
    tz_offset = csv_offset if args.tz_offset_hours is None else \
        timedelta(hours=args.tz_offset_hours)
    tz = timezone(tz_offset) if tz_offset is not None else timezone.utc
    print(f"Alicat log : {alicat_path}")
    print(f"  {len(alicat)} rows, {alicat['timestamp'].iloc[0]} .. "
          f"{alicat['timestamp'].iloc[-1]}  (CSV offset {csv_offset})")
    print(f"EC clock   : localized as UTC{tz_offset}, "
          f"skew correction {args.time_offset_seconds:+.3f} s")
    print(f".mpt files : {len(mpt_paths)}")

    # Alicat series on an epoch-seconds grid for interpolation.
    alicat_epoch = alicat["timestamp"].map(lambda t: t.timestamp()).to_numpy()
    flow_cols = ["pressure", "volumetric_flow", "mass_flow", "temperature",
                 "pressure_setpoint"]

    merged_all = []
    summary_rows = []
    for mpt_path in mpt_paths:
        stem = os.path.splitext(os.path.basename(mpt_path))[0]
        start_naive, mpt = read_mpt(mpt_path)
        start_abs = start_naive.replace(tzinfo=tz) + timedelta(
            seconds=args.time_offset_seconds)
        mpt = mpt.copy()
        mpt["abs_time"] = start_abs + pd.to_timedelta(mpt["time/s"], unit="s")
        mpt["epoch_s"] = mpt["abs_time"].map(lambda t: t.timestamp())
        for c in flow_cols:
            mpt[c] = np.interp(mpt["epoch_s"], alicat_epoch, alicat[c].to_numpy(),
                               left=np.nan, right=np.nan)
        mpt["file"] = stem
        merged_all.append(mpt)

        out_cols = ["abs_time", "epoch_s", "file", "time/s", "freq/Hz",
                    "<Ewe>/V", "<I>/mA"] + flow_cols
        out = mpt[[c for c in out_cols if c in mpt.columns]]
        out_path = os.path.join(args.out_dir, f"{stem}_correlated.csv")
        out.to_csv(out_path, index=False,
                   date_format="%Y-%m-%dT%H:%M:%S.%f%z")
        n_in = int(mpt["pressure"].notna().sum())
        print(f"  {stem}: {len(mpt)} rows, start {start_abs.isoformat()}, "
              f"{n_in}/{len(mpt)} rows inside Alicat time range -> {out_path}")

        # Correlations of current vs flow/pressure (rows within Alicat range).
        sub = mpt.dropna(subset=["<I>/mA", "volumetric_flow", "mass_flow", "pressure"])
        row = {"file": stem, "n": len(sub)}
        for cur in ("<I>/mA",):
            for c in ("volumetric_flow", "mass_flow", "pressure"):
                if len(sub) > 2:
                    row[f"pearson_{cur}_vs_{c}"] = sub[cur].corr(sub[c])
                    row[f"spearman_{cur}_vs_{c}"] = sub[cur].corr(sub[c], method="spearman")
        row["absI_vs_volumetric_flow_pearson"] = \
            sub["<I>/mA"].abs().corr(sub["volumetric_flow"])
        summary_rows.append(row)

    merged = pd.concat(merged_all, ignore_index=True)
    all_path = os.path.join(args.out_dir, "all_mpt_correlated.csv")
    cols = ["abs_time", "epoch_s", "file", "time/s", "freq/Hz",
            "<Ewe>/V", "<I>/mA"] + flow_cols
    merged[[c for c in cols if c in merged.columns]].to_csv(
        all_path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")

    # Overall summary row (all files pooled).
    sub = merged.dropna(subset=["<I>/mA", "volumetric_flow", "mass_flow", "pressure"])
    overall = {"file": "ALL", "n": len(sub)}
    for c in ("volumetric_flow", "mass_flow", "pressure"):
        overall[f"pearson_<I>/mA_vs_{c}"] = sub["<I>/mA"].corr(sub[c])
        overall[f"spearman_<I>/mA_vs_{c}"] = sub["<I>/mA"].corr(sub[c], method="spearman")
    overall["absI_vs_volumetric_flow_pearson"] = \
        sub["<I>/mA"].abs().corr(sub["volumetric_flow"])
    summary_rows.append(overall)
    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.out_dir, "correlation_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"wrote {all_path} ({len(merged)} rows) and {summary_path}")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.to_string(index=False))

    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available, skipping plots")
            return
        for mpt in merged_all:
            stem = mpt["file"].iloc[0]
            sub = mpt.dropna(subset=["pressure"])
            if sub.empty:
                continue
            t = sub["abs_time"]
            fig, ax1 = plt.subplots(figsize=(11, 5))
            ax1.plot(t, sub["<I>/mA"], color="tab:blue", lw=1,
                     label="<I>/mA (EC)")
            ax1.set_xlabel("absolute time")
            ax1.set_ylabel("current <I> [mA]", color="tab:blue")
            ax1.tick_params(axis="y", labelcolor="tab:blue")
            ax2 = ax1.twinx()
            ax2.plot(t, sub["volumetric_flow"], color="tab:red", lw=1,
                     label="volumetric flow")
            ax2.plot(t, sub["pressure"], color="tab:green", lw=1, ls="--",
                     label="pressure")
            ax2.set_ylabel("H2 volumetric flow [ml/min] / pressure [psi]")
            fig.autofmt_xdate()
            fig.legend(loc="upper right")
            fig.tight_layout()
            png1 = os.path.join(args.out_dir, f"{stem}_timeseries.png")
            fig.savefig(png1, dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(6, 5))
            sc = ax.scatter(sub["volumetric_flow"], sub["<I>/mA"],
                            c=sub["epoch_s"], cmap="viridis", s=12)
            ax.set_xlabel("H2 volumetric flow [ml/min]")
            ax.set_ylabel("current <I> [mA]")
            r = sub["<I>/mA"].corr(sub["volumetric_flow"])
            ax.set_title(f"{stem}: Pearson r = {r:.3f}")
            fig.colorbar(sc, ax=ax, label="time [epoch s]")
            fig.tight_layout()
            png2 = os.path.join(args.out_dir, f"{stem}_I_vs_flow.png")
            fig.savefig(png2, dpi=150)
            plt.close(fig)
            print(f"wrote {png1} and {png2}")


if __name__ == "__main__":
    main()
