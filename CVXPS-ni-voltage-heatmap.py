"""
Ni CV-XPS voltage heatmaps: correlate each Ni-data .xy with its EC-Lab .mpt
(matched via the .xy "Group:" line) and plot Au-corrected counts/s with the
folded CV potential on the y-axis instead of plain time.

- 1 heatmap row per energy series (one full sweep through all binding
  energies, grouped by scan number). All CV cycles are stacked on the y-axis:
  within a cycle the sweep is folded (rising y = V, falling y = 2*V_HI - V)
  and each cycle is offset by one cycle span; tick labels show actual V.
- x = Au-corrected binding energy (Au_ref_Fixed_energy_energy_corrections.csv).
- Plus y-smoothed variants averaging 3/5/9/15 series rows.

Time bases: .mpt "Acquisition started on" is local (UTC+1 h); .xy timestamps
are already UTC. The EC and XPS computers have different clocks, so a
TIME_OFFSET_SECONDS = 64 s offset (EC ahead of XPS) is applied. Voltage and
cycle number at each XPS scan are linearly interpolated from the CV at the
scan's absolute UTC time.

Usage: python CVXPS-ni-voltage-heatmap.py [xy_file ...]
       (defaults to the four .xy files in the CVXPS "Ni data" folder)
"""

import os
import sys
from bisect import bisect_left
from datetime import timedelta, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(mod_name, file_name):
    spec = importlib.util.spec_from_file_location(
        mod_name, os.path.join(_HERE, file_name))
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = m
    spec.loader.exec_module(m)
    return m


corr_mod = _load("cvxps_correlate_channel", "CVXPS-correlate-channel.py")
ni_mod = _load("cvxps_ni_time_heatmap", "CVXPS-ni-time-heatmap.py")

parse_mpt = corr_mod.parse_mpt
parse_xy_rows = ni_mod.parse_xy_rows
load_corrections = ni_mod.load_corrections
save_fig = ni_mod.save_fig
CORR_CSV = ni_mod.CORR_CSV
BE_BIN = ni_mod.BE_BIN
NI_DIR = ni_mod.NI_DIR
DEFAULT_FILES = ni_mod.DEFAULT_FILES
MPT_DIR = os.path.join(NI_DIR, "MEA4_Ni - renamed")
UTC = timezone.utc
UTC_OFFSET_HOURS = 1.0
# EC and XPS computers run on different clocks: EC computer is 64 s ahead
TIME_OFFSET_SECONDS = 64.0
corr_mod.TIME_OFFSET_SECONDS = TIME_OFFSET_SECONDS
V_BIN = 0.025  # V, fixed y-bin width


def xy_group(xy_file):
    """Return the .xy 'Group:' header value, e.g. '02_CV_O_tracking_3mbar_2mV/s'."""
    with open(xy_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("# Group:"):
                return line.split(":", 1)[1].strip()
    raise ValueError(f"no Group header in {xy_file}")


def mpt_for_xy(xy_file):
    """Map .xy Group name to the .mpt file: '02_CV_..._2mV/s' -> '02_CV_..._2mV_s.mpt'."""
    group = xy_group(xy_file)
    name = group.replace("/", "_") + ".mpt"
    path = os.path.join(MPT_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no .mpt for group '{group}': {path}")
    return path


def interpolate(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_left(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    y0, y1 = ys[i - 1], ys[i]
    return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def process_file(xy_file, corr):
    name = os.path.splitext(os.path.basename(xy_file))[0]
    out_dir = os.path.dirname(xy_file)
    mpt_file = mpt_for_xy(xy_file)
    print(f"[{name}] .mpt: {os.path.basename(mpt_file)}")

    # --- CV voltage + cycle number on absolute UTC time ---
    start_local, start_epoch, cv_rows = parse_mpt(mpt_file)
    cv_t = [r["abs_epoch"] for r in cv_rows]
    cv_ewe = [r["Ewe_V"] for r in cv_rows]
    cv_cyc = [r["cycle"] for r in cv_rows]
    # use the actual CV vertex potentials (rounded to 0.05 V) so the folded
    # y-axis has no empty margins beyond the swept range
    v_lo = float(np.round(min(cv_ewe) / 0.05) * 0.05)
    v_hi = float(np.round(max(cv_ewe) / 0.05) * 0.05)
    print(f"[{name}] CV: {len(cv_rows)} rows, Ewe {min(cv_ewe):.3f}..{max(cv_ewe):.3f} V, "
          f"cycles {min(cv_cyc):g}..{max(cv_cyc):g} -> V_LO={v_lo:g}, V_HI={v_hi:g}, "
          f"offset {TIME_OFFSET_SECONDS:g} s")

    # --- XPS scan rows ---
    print(f"[{name}] parsing {os.path.getsize(xy_file)/1e6:.0f} MB ...")
    channels, rows = parse_xy_rows(xy_file)
    last_t = None
    for r in rows:
        if r["time"] is None:
            r["time"] = last_t
        else:
            last_t = r["time"]
    rows.sort(key=lambda r: r["time"])

    # voltage + cycle at each scan row (UTC epoch), interpolated from CV
    for r in rows:
        r["epoch"] = r["time"].replace(tzinfo=UTC).timestamp()
        r["V"] = interpolate(r["epoch"], cv_t, cv_ewe)
        r["cyc"] = interpolate(r["epoch"], cv_t, cv_cyc)

    # --- group into energy series (1 series = 1 sweep of all BEs) ---
    series_ids = sorted({r["scan"] for r in rows})
    sid_pos = {s: k for k, s in enumerate(series_ids)}
    n_series = len(series_ids)
    series_V = np.zeros(n_series)
    series_C = np.zeros(n_series)
    series_n = np.zeros(n_series)
    for r in rows:
        k = sid_pos[r["scan"]]
        series_V[k] += r["V"]
        series_C[k] += r["cyc"]
        series_n[k] += 1
    series_V /= np.maximum(series_n, 1)
    series_C /= np.maximum(series_n, 1)
    # keep series in time order (rows already sorted by time)
    t0 = rows[0]["time"]
    series_time = np.zeros(n_series)
    for r in rows:
        series_time[sid_pos[r["scan"]]] += (r["time"] - t0).total_seconds()
    series_time /= np.maximum(series_n, 1) / 60.0
    order = np.argsort(series_time, kind="stable")
    series_ids = [series_ids[k] for k in order]
    series_V = series_V[order]
    series_C = series_C[order]
    series_time = series_time[order]

    # folded within-cycle y (rising y=V, falling y=2*V_HI-V), then stack ALL CV
    # cycles on the y-axis: y = (cycle-1)*cycle_span + y_folded
    cycle_span = 2 * (v_hi - v_lo)
    direction = np.zeros(n_series)
    dir_now = 1.0
    for k in range(n_series):
        if k > 0:
            dv = series_V[k] - series_V[k - 1]
            if abs(dv) > 1e-3:
                dir_now = 1.0 if dv > 0 else -1.0
        direction[k] = dir_now
    y_folded = np.where(direction > 0, series_V, 2 * v_hi - series_V)
    y_all = (series_C - 1.0) * cycle_span + (y_folded - v_lo)
    y_max = (max(cv_cyc) - 1.0) * cycle_span + (2 * v_hi - v_lo - v_lo)

    # --- corrected BE grid + series heatmap in (folded y, BE) ---
    corr_arr = np.array([corr.get(ch, 0.0) for ch in channels])
    ch_pos = {ch: j for j, ch in enumerate(channels)}
    counts = np.full((len(rows), len(channels)), np.nan)
    nominal = np.array([r["nominal_BE"] for r in rows], dtype=float)
    for i, r in enumerate(rows):
        for ch, c in r["counts"].items():
            counts[i, ch_pos[ch]] = c
    be_corr = nominal[:, None] + corr_arr[None, :]
    be_min, be_max = np.nanmin(be_corr), np.nanmax(be_corr)
    edges = np.arange(be_min, be_max + BE_BIN, BE_BIN)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = len(centers)
    bin_e = np.clip(((be_corr - be_min) / BE_BIN).astype(int), 0, n_bins - 1)

    y_edges = np.arange(0.0, y_max + V_BIN, V_BIN)
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    n_y = len(y_centers)
    bin_y = np.clip((y_all / V_BIN).astype(int), 0, n_y - 1)

    H = np.zeros((n_y, n_bins))
    Hn = np.zeros((n_y, n_bins))
    # series index in the time-ordered series arrays
    ser_time_pos = {s: k for k, s in enumerate(series_ids)}
    ser_idx = np.array([ser_time_pos[sid_pos[r["scan"]]] for r in rows])
    flat_bin_e = bin_e.ravel()
    flat_bin_y = np.repeat(bin_y[ser_idx], len(channels))
    flat_counts = counts.ravel()
    valid = ~np.isnan(flat_counts)
    np.add.at(Hn, (flat_bin_y[valid], flat_bin_e[valid]), 1.0)
    np.add.at(H, (flat_bin_y[valid], flat_bin_e[valid]), flat_counts[valid])
    H = np.where(Hn > 0, H / np.maximum(Hn, 1), np.nan)
    print(f"[{name}] {n_series} series x {n_y} V-bins x {n_bins} BE bins")

    def plot_heat(y_c, Hm, out_png, title):
        fig, ax = plt.subplots(figsize=(10, 10))
        pos = Hm[Hm > 0]
        vmax = np.nanpercentile(Hm, 99.5)
        vmin = max(1.0, np.nanpercentile(pos, 1)) if pos.size else 1.0
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = max(vmin * 10, np.nanmax(Hm)) if np.isfinite(np.nanmax(Hm)) else 10.0
        im = ax.pcolormesh(centers, y_c, np.ma.masked_invalid(Hm), shading="auto",
                           cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax))
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("counts/s (log)")
        ax.set_xlabel("Binding energy (eV, Au-corrected)")
        ax.set_ylabel("Ewe (V)")
        ax.set_title(title)
        ax.set_ylim(0.0, y_max)
        ticks = np.arange(0.0, y_max + 1e-9, 0.2)
        ax.set_yticks(ticks)
        # tick labels show the actual potential within the current CV cycle
        labels = []
        for t in ticks:
            yp = v_lo + (t % cycle_span)
            labels.append(f"{yp:.1f}" if yp <= v_hi + 1e-9 else f"{2 * v_hi - yp:.1f}")
        ax.set_yticklabels(labels)
        ax.invert_xaxis()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        save_fig(fig, out_png)
        plt.close(fig)
        print(f"[{name}] saved {out_png}")

    out_png = os.path.join(out_dir, f"{name}_allcycles_heatmap.png")
    plot_heat(y_centers, H, out_png,
              f"{name}: Au-corrected counts/s vs potential, all CV cycles stacked "
              f"(1 row per energy series, {TIME_OFFSET_SECONDS:g}s offset)")

    # y-smoothed variants (average several series rows)
    def smooth_y(matrix, window):
        if window <= 1:
            return matrix.copy()
        pad = window // 2
        padded = np.pad(matrix, ((pad, pad), (0, 0)), mode="edge")
        kernel = np.ones(window) / window
        return np.apply_along_axis(
            lambda col: np.convolve(col, kernel, mode="valid"), 0, padded)

    # smooth in series space, then rebin into y bins
    Hs = np.zeros((n_series, n_bins))
    Hsn = np.zeros((n_series, n_bins))
    flat_ser = np.repeat(ser_idx, len(channels))
    np.add.at(Hsn, (flat_ser[valid], flat_bin_e[valid]), 1.0)
    np.add.at(Hs, (flat_ser[valid], flat_bin_e[valid]), flat_counts[valid])
    Hs = np.where(Hsn > 0, Hs / np.maximum(Hsn, 1), np.nan)
    for window in (3, 5, 9, 15):
        Hsm = smooth_y(Hs, window)
        # rebin smoothed series into voltage bins
        Hv = np.zeros((n_y, n_bins))
        Hvn = np.zeros((n_y, n_bins))
        flat_ser_y = bin_y  # y bin per series row
        for k in range(n_series):
            yb = flat_ser_y[k]
            Hvn[yb] += 1
            Hv[yb] += np.where(np.isnan(Hsm[k]), 0.0, Hsm[k])
        Hv = np.where(Hvn > 0, Hv / np.maximum(Hvn, 1), np.nan)
        out_s = os.path.join(out_dir, f"{name}_allcycles_heatmap_smooth{window}.png")
        plot_heat(y_centers, Hv, out_s,
                  f"{name}: all-cycles heatmap averaged over {window} series rows")

    # CSV: series table (series, time_min, Ewe_V, cycle, y_all) + spectrum per series
    out_csv = os.path.join(out_dir, f"{name}_allcycles_heatmap.csv")
    import csv as _csv
    with open(out_csv, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["series", "time_min", "Ewe_V", "cycle", "y_all_V"] +
                   [f"{c:.3f}" for c in centers])
        for k in range(n_series):
            w.writerow([series_ids[k], f"{series_time[k]:.4f}", f"{series_V[k]:.4f}",
                        f"{series_C[k]:.4f}", f"{y_all[k]:.4f}"] +
                       [f"{v:.4f}" if not np.isnan(v) else "" for v in Hs[k]])
    print(f"[{name}] saved {out_csv}")


def main():
    corr = load_corrections(CORR_CSV)
    files = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_FILES
    for xy in files:
        process_file(xy, corr)


if __name__ == "__main__":
    main()
