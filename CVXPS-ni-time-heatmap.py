"""
Ni CV-XPS time heatmap from FixedEnergies channel-split .xy files (no EC correlation).

Each .xy file (e.g. "Ni data/01_Ni_test_O1s_2mVs.xy") contains several fixed
binding energies measured one by one; each energy block holds repeated scans,
and every scan records all detector channels (one data row per channel).

Pipeline:
1. Parse the .xy file: per scan occurrence (row), per channel -> counts/s,
   acquisition time, and the nominal region binding energy.
2. Apply the Au per-channel energy correction (Au_ref_Fixed_energy_energy_
   corrections.csv): corrected BE = nominal region BE + correction_eV[channel].
3. Build one spectrum per energy series: average the repeated scans of each
   energy block onto the corrected-BE axis (all channels of the block).
4. Heatmap: x = corrected binding energy, y = time since first scan, color =
   counts/s (log scale) -- one row per scan occurrence.

Usage: python CVXPS-ni-time-heatmap.py [xy_file ...]
       (defaults to the four files in the CVXPS "Ni data" folder)
"""

import csv
import os
import re
import sys
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

NI_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS\Ni data"
DEFAULT_FILES = [
    os.path.join(NI_DIR, "01_Ni_test_O1s_2mVs.xy"),
    os.path.join(NI_DIR, "02_Ni_test_Ni2p_2mVs.xy"),
    os.path.join(NI_DIR, "03_Ni_test_O1s_5mVs.xy"),
    os.path.join(NI_DIR, "04_Ni_test_Ni2p_5mVs.xy"),
]
CORR_CSV = (r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS"
            r"\Au_ref_Fixed_energy_energy_corrections.csv")

BE_BIN = 0.02  # eV bin width for the corrected energy axis


def save_fig(fig, path, dpi=150):
    """OneDrive file locks: retry savefig 5x with 2 s sleep."""
    for attempt in range(5):
        try:
            fig.savefig(path, dpi=dpi)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(2)


def load_corrections(csv_file):
    corr = {}
    with open(csv_file, "r", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        i_ch = header.index("channel")
        i_c = header.index("correction_eV")
        for row in r:
            corr[int(row[i_ch])] = float(row[i_c])
    return corr


def parse_xy_rows(filename):
    """Parse FixedEnergies .xy with one data row per channel block.

    Returns (channels, rows) where rows is a list of dicts per scan occurrence:
      {time: datetime, nominal_BE, counts: {channel: counts/s}}.
    """
    region = None
    channels = []
    rows = []
    cur = None
    cur_ch = None
    date_re = re.compile(r"#\s*Acquisition Date:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
    block_re = re.compile(
        r"#\s*Cycle:\s*\d+\s*,\s*Curve:\s*\d+\s*,\s*Scan:\s*(\d+)"
        r"\s*,\s*Channel:\s*(\d+)\s*$")
    data_re = re.compile(r"^(\d+)\s+([-+0-9.Ee]+)\s+[-+0-9.Ee]+\s*$")
    awaiting_date = False
    with open(filename, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = re.match(r"#\s*Region:\s*(.+?)\s*$", line)
            if m:
                em = re.match(r"^(.+?)\s+(-?\d+(?:\.\d+)?)\s*$", m.group(1))
                if em:
                    region = float(em.group(2))
                continue
            m = date_re.match(line)
            if m:
                # the Acquisition Date line follows the block header; it belongs
                # to the current scan row when we just opened a new row
                if awaiting_date and cur is not None:
                    cur["time"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                    awaiting_date = False
                continue
            m = block_re.match(line)
            if m:
                ch = int(m.group(2))
                cur_ch = ch
                if ch == 0:
                    cur = {"time": None, "scan": int(m.group(1)),
                           "nominal_BE": region, "counts": {}}
                    rows.append(cur)
                    awaiting_date = True
                if ch not in channels:
                    channels.append(ch)
                continue
            m = data_re.match(line)
            if m and cur is not None and cur_ch is not None:
                cur["counts"][cur_ch] = float(m.group(2))
    channels.sort()
    return channels, rows


def process_file(xy_file, corr):
    name = os.path.splitext(os.path.basename(xy_file))[0]
    out_dir = os.path.dirname(xy_file)
    print(f"[{name}] parsing {os.path.getsize(xy_file)/1e6:.0f} MB ...")
    channels, rows = parse_xy_rows(xy_file)
    print(f"[{name}] {len(rows)} scan rows x {len(channels)} channels")

    # fallback: rows without a parsed time get the previous row's time
    last_t = None
    for r in rows:
        if r["time"] is None:
            r["time"] = last_t
        else:
            last_t = r["time"]
    rows.sort(key=lambda r: r["time"])  # ensure monotonic time axis
    t0 = rows[0]["time"]

    # corrected BE per channel, per nominal energy
    corr_arr = np.array([corr.get(ch, 0.0) for ch in channels])
    # matrix counts[row, channel]
    ch_pos = {ch: j for j, ch in enumerate(channels)}
    counts = np.full((len(rows), len(channels)), np.nan)
    nominal = np.array([r["nominal_BE"] for r in rows], dtype=float)
    for i, r in enumerate(rows):
        for ch, c in r["counts"].items():
            counts[i, ch_pos[ch]] = c

    # x grid over corrected BE
    be_corr = nominal[:, None] + corr_arr[None, :]  # [row, ch]
    be_min, be_max = np.nanmin(be_corr), np.nanmax(be_corr)
    edges = np.arange(be_min, be_max + BE_BIN, BE_BIN)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = len(centers)
    bin_idx = np.clip(((be_corr - be_min) / BE_BIN).astype(int), 0, n_bins - 1)

    # ---- group scan rows into energy series: 1 series = 1 row ----
    # A series = all scans sharing the same scan number across the energy
    # blocks, i.e. one full sweep through all binding energies.
    series_ids = sorted({r["scan"] for r in rows})
    sid_pos = {s: k for k, s in enumerate(series_ids)}
    n_series = len(series_ids)
    series_time = np.zeros(n_series)
    for i, r in enumerate(rows):
        series_time[sid_pos[r["scan"]]] += (r["time"] - t0).total_seconds()
    series_n = np.zeros(n_series)
    for r in rows:
        series_n[sid_pos[r["scan"]]] += 1
    series_time = series_time / np.maximum(series_n, 1) / 60.0  # mean time, min

    # bin every (scan row, channel) point into its series row
    H = np.zeros((n_series, n_bins))
    Hn = np.zeros((n_series, n_bins))
    ser_idx = np.array([sid_pos[r["scan"]] for r in rows])
    rows_idx = np.repeat(np.arange(len(rows)), len(channels))
    flat_bin = bin_idx.ravel()
    flat_counts = counts.ravel()
    valid = ~np.isnan(flat_counts)
    np.add.at(H, (ser_idx[rows_idx[valid]], flat_bin[valid]), flat_counts[valid])
    np.add.at(Hn, (ser_idx[rows_idx[valid]], flat_bin[valid]), 1.0)
    H = np.where(Hn > 0, H / np.maximum(Hn, 1), np.nan)
    print(f"[{name}] {n_series} energy series (scan sweeps) x {n_bins} BE bins")

    # ---- heatmap PNG: one row per energy series, time on y-axis ----
    order = np.argsort(series_time, kind="stable")
    fig, ax = plt.subplots(figsize=(10, 10))
    vmax = np.nanpercentile(H, 99.5)
    vmin = max(1.0, np.nanpercentile(H[H > 0], 1)) if np.any(H > 0) else 1.0
    im = ax.pcolormesh(centers, series_time[order], H[order], shading="auto",
                       cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax))
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("counts/s (log)")
    ax.set_xlabel("Binding energy (eV, Au-corrected)")
    ax.set_ylabel("Time (min)")
    ax.set_title(f"{name}: Au-corrected counts/s, one row per energy series")
    ax.invert_xaxis()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out_png = os.path.join(out_dir, f"{name}_series_heatmap.png")
    save_fig(fig, out_png)
    plt.close(fig)
    print(f"[{name}] saved {out_png}")

    # ---- y-smoothed heatmaps: average several series rows together ----
    def smooth_y(matrix, window):
        """Moving average along y (time/series) axis with given odd window size."""
        if window <= 1:
            return matrix.copy()
        pad = window // 2
        padded = np.pad(matrix, ((pad, pad), (0, 0)), mode="edge")
        kernel = np.ones(window) / window
        return np.apply_along_axis(
            lambda col: np.convolve(col, kernel, mode="valid"), 0, padded)

    H_ord = H[order]
    t_ord = series_time[order]
    for window in (3, 5, 9, 15):
        h_smooth = smooth_y(H_ord, window)
        fig, ax = plt.subplots(figsize=(10, 10))
        im = ax.pcolormesh(centers, t_ord, np.ma.masked_invalid(h_smooth),
                           shading="auto", cmap="viridis",
                           norm=LogNorm(vmin=vmin, vmax=vmax))
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("counts/s (log)")
        ax.set_xlabel("Binding energy (eV, Au-corrected)")
        ax.set_ylabel("Time (min)")
        ax.set_title(f"{name}: heatmap averaged over {window} series rows")
        ax.invert_xaxis()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        out_s = os.path.join(out_dir, f"{name}_series_heatmap_smooth{window}.png")
        save_fig(fig, out_s)
        plt.close(fig)
        print(f"[{name}] saved {out_s}")

    # ---- time-averaged spectrum over all series ----
    with np.errstate(all="ignore"):
        spec_all = np.nanmean(H, axis=0)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(centers, spec_all, "-", lw=2.5, color="black")
    ax.set_xlabel("Binding energy (eV, Au-corrected)")
    ax.set_ylabel("counts/s (averaged over all series)")
    ax.set_title(f"{name}: Au-corrected spectrum (all {n_series} energy series averaged)")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_spec = os.path.join(out_dir, f"{name}_spectrum_corrected.png")
    save_fig(fig, out_spec)
    plt.close(fig)
    print(f"[{name}] saved {out_spec}")

    # CSV: time-averaged spectrum
    out_csv = os.path.join(out_dir, f"{name}_spectrum_corrected.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["BE_corrected_eV", "counts_avg"])
        for j in range(n_bins):
            w.writerow([f"{centers[j]:.3f}",
                        f"{spec_all[j]:.4f}" if not np.isnan(spec_all[j]) else ""])
    print(f"[{name}] saved {out_csv}")

    # CSV: one spectrum per energy series (heatmap matrix, time-ordered)
    out_hm = os.path.join(out_dir, f"{name}_series_heatmap.csv")
    with open(out_hm, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "time_min"] + [f"{c:.3f}" for c in centers])
        for k in order:
            w.writerow([series_ids[k], f"{series_time[k]:.4f}"] +
                       [f"{v:.4f}" if not np.isnan(v) else "" for v in H[k]])
    print(f"[{name}] saved {out_hm}")


def main():
    corr = load_corrections(CORR_CSV)
    files = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_FILES
    for xy in files:
        process_file(xy, corr)


if __name__ == "__main__":
    main()
