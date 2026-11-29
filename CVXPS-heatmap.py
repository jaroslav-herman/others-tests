"""Plot counts/s across binding energy and average elapsed scan time."""

import glob
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS\CV_5mbar_Fixed_energy_5mVs_03"
OUT_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS\CV_5mbar_Fixed_energy_5mVs_Ir_02"
PLOT_FILE = os.path.join(OUT_DIR, "spectra_heatmap.png")
N_SCANS = 340
INITIAL_VOLTAGE_V = 1.33
MIN_VOLTAGE_V = 0.5
MAX_VOLTAGE_V = 2.0
SCAN_RATE_V_PER_S = 0.005
VOLTAGE_TICK_STEP_V = 0.5


def voltage_at_time(elapsed_seconds):
    initial_down_seconds = (INITIAL_VOLTAGE_V - MIN_VOLTAGE_V) / SCAN_RATE_V_PER_S
    half_cycle_seconds = (MAX_VOLTAGE_V - MIN_VOLTAGE_V) / SCAN_RATE_V_PER_S
    if elapsed_seconds < initial_down_seconds:
        return INITIAL_VOLTAGE_V - SCAN_RATE_V_PER_S * elapsed_seconds

    cycle_seconds = 2 * half_cycle_seconds
    cycle_time = (elapsed_seconds - initial_down_seconds) % cycle_seconds
    if cycle_time < half_cycle_seconds:
        return MIN_VOLTAGE_V + SCAN_RATE_V_PER_S * cycle_time
    return MAX_VOLTAGE_V - SCAN_RATE_V_PER_S * (cycle_time - half_cycle_seconds)


def voltage_tick_times(duration_seconds):
    initial_down_seconds = (INITIAL_VOLTAGE_V - MIN_VOLTAGE_V) / SCAN_RATE_V_PER_S
    half_cycle_seconds = (MAX_VOLTAGE_V - MIN_VOLTAGE_V) / SCAN_RATE_V_PER_S
    cycle_seconds = 2 * half_cycle_seconds
    segments = [(0.0, INITIAL_VOLTAGE_V, MIN_VOLTAGE_V)]

    cycle_start = initial_down_seconds
    while cycle_start <= duration_seconds:
        segments.extend(
            [
                (cycle_start, MIN_VOLTAGE_V, MAX_VOLTAGE_V),
                (cycle_start + half_cycle_seconds, MAX_VOLTAGE_V, MIN_VOLTAGE_V),
            ]
        )
        cycle_start += cycle_seconds

    tick_times = set()
    for start_time, start_voltage, end_voltage in segments:
        lower_voltage, upper_voltage = sorted((start_voltage, end_voltage))
        levels = np.arange(
            np.ceil(lower_voltage / VOLTAGE_TICK_STEP_V) * VOLTAGE_TICK_STEP_V,
            upper_voltage + 1e-9,
            VOLTAGE_TICK_STEP_V,
        )
        levels = np.append(levels, [start_voltage, end_voltage])
        for voltage in levels:
            elapsed = start_time + abs(voltage - start_voltage) / SCAN_RATE_V_PER_S
            if elapsed <= duration_seconds + 1e-9:
                tick_times.add(round(elapsed, 6))

    return np.asarray(sorted(tick_times))

plt.rcParams["text.usetex"] = False

files = sorted(glob.glob(os.path.join(OUT_DIR, "*.dat")))
if not files:
    raise FileNotFoundError(f"No .dat region files found in {OUT_DIR}")

energies = []
counts_by_energy = []
times_by_energy = []

for path in files:
    energy = None
    counts = []
    times = []
    day_offset = 0
    previous_seconds = None
    with open(path, encoding="utf-8") as region_file:
        for line_number, line in enumerate(region_file, start=1):
            if "# Binding Energy:" in line:
                match = re.search(r"([-\d.]+)", line.split(":", 1)[1])
                if match:
                    energy = float(match.group(1))
                continue
            if line.startswith("#") or not line.strip():
                continue

            fields = line.split()
            if len(fields) < 4:
                raise ValueError(
                    f"Expected timestamp, counts, and error in {path}:{line_number}"
                )
            try:
                timestamp = datetime.strptime(
                    f"{fields[0]} {fields[1]}", "%H:%M:%S UTC"
                )
                counts.append(float(fields[2]))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid timestamp or counts in {path}:{line_number}"
                ) from exc

            seconds = (
                timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second
            )
            if previous_seconds is not None and seconds < previous_seconds:
                day_offset += 86400
            times.append(seconds + day_offset)
            previous_seconds = seconds

    if energy is None:
        raise ValueError(f"Missing binding energy in {path}")

    energies.append(energy)
    counts_by_energy.append(np.asarray(counts[:N_SCANS]))
    times_by_energy.append(np.asarray(times[:N_SCANS]))

order = np.argsort(energies)
energies = np.asarray(energies)[order]
counts_by_energy = [counts_by_energy[index] for index in order]
times_by_energy = [times_by_energy[index] for index in order]
n_scans = max(counts.size for counts in counts_by_energy)
if n_scans == 0:
    raise ValueError(f"No scan data found in region files in {OUT_DIR}")

data = np.full((len(files), n_scans), np.nan)
time_data = np.full((len(files), n_scans), np.nan)
for row, (counts, times) in enumerate(zip(counts_by_energy, times_by_energy)):
    data[row, :counts.size] = counts
    time_data[row, :times.size] = times

average_times = np.nanmean(time_data, axis=0)
elapsed_minutes = (average_times - average_times[0]) / 60
print(
    f"Loaded {data.shape[0]} energies x {data.shape[1]} scans; "
    f"averaged timestamps across {len(files)} datasets"
)

if energies.size == 1:
    energy_edges = np.array([energies[0] - 0.5, energies[0] + 0.5])
else:
    midpoints = (energies[:-1] + energies[1:]) / 2
    energy_edges = np.concatenate(
        ([energies[0] - (midpoints[0] - energies[0])], midpoints,
         [energies[-1] + (energies[-1] - midpoints[-1])])
    )
if elapsed_minutes.size == 1:
    time_edges = np.array([elapsed_minutes[0] - 0.5, elapsed_minutes[0] + 0.5])
else:
    time_midpoints = (elapsed_minutes[:-1] + elapsed_minutes[1:]) / 2
    time_edges = np.concatenate(
        ([elapsed_minutes[0] - (time_midpoints[0] - elapsed_minutes[0])],
         time_midpoints,
         [elapsed_minutes[-1] + (elapsed_minutes[-1] - time_midpoints[-1])])
    )

fig, ax = plt.subplots(figsize=(9, 6))
heatmap = ax.pcolormesh(
    energy_edges, time_edges, data.T, shading="flat", cmap="magma"
)
ax.set_xlabel("Binding energy (eV)")
ax.set_ylabel("Time since first scan (min)")
ax.set_title("O1s spectra heatmap (scan times averaged across energies)")
ax.invert_xaxis()
fig.colorbar(heatmap, ax=ax, label="counts / s")

voltage_ax = ax.twinx()
voltage_ax.set_ylim(ax.get_ylim())
voltage_ticks = voltage_tick_times(elapsed_minutes[-1] * 60)
voltage_ax.set_yticks(voltage_ticks / 60)
voltage_ax.set_yticklabels(
    [f"{voltage_at_time(seconds):.2f}" for seconds in voltage_ticks]
)
voltage_ax.set_ylabel("Voltage (V)")

fig.tight_layout()
fig.savefig(PLOT_FILE, dpi=150)
print(f"Saved heatmap to {PLOT_FILE}")
plt.show()
