"""
Read the exported per-binding-energy region files (regions/*.dat),
each with two data columns: counts/s and ErrorBar,
and plot x vs y for the first 3 files.
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS\CV_5mbar_Fixed_energy_5mVs_02"
PLOT_FILE = r"C:\Users\Herman\OneDrive - Univerzita Karlova\CVXPS\CV_5mbar_Fixed_energy_5mVs_02\first3_regions.png"

# --- read the files -------------------------------------------------
files = sorted(glob.glob(os.path.join(OUT_DIR, "*.dat")))
print(files)
print(f"Found {len(files)} region files")

fig, ax = plt.subplots(1, 1, figsize=(5, 15), sharex=True)

for path in files[12:16]:
    print(f"reading {path} ...")
    # read metadata from comment header (energy in eV)
    energy = None
    with open(path) as f:
        for line in f:
            if "# Binding Energy:" in line:
                energy = float(line.split(":")[1].replace("eV", "").strip())
                break

    # load counts/s and ErrorBar; '#' comment lines are skipped automatically
    y, error = np.loadtxt(path, comments="#", usecols=(1, 2), unpack=True)

    ax.plot(y/np.mean(y), "-", ms=4)
    ax.set_xlabel("counts / s")
    ax.set_ylabel("ErrorBar")
    ax.set_title(f"O1s {energy} eV\n({os.path.basename(path)}, {len(y)} scans)")
    ax.grid(alpha=0.3)

fig.suptitle("First 3 region files: ErrorBar vs counts/s")
fig.tight_layout()
fig.savefig(PLOT_FILE, dpi=150)
print(f"saved plot to {PLOT_FILE}")
plt.show()