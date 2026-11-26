# Local EIS Analysis Guide for Desktop Vibe

**Purpose**: This guide enables you to continue EIS data analysis for samples 474, 499, and 505 in a new Desktop Vibe session, working locally with the same workflows and configurations.

---

## 📋 Current State Summary

### Completed Work
- **Samples processed**: 474, 498, 499, 505
- **Standard EIS processing**: All samples processed via `AEMs/process_eis_data.py`
- **Dedicated linear fit analyses**: All samples have:
  - `c1_linear_XXX/` - C1 capacitance analysis
  - `r0_linear_XXX/` - R0 ohmic resistance analysis
  - `C2_linear_XXX/` - C2 capacitance analysis
  - `R2_linear_XXX/` - R2 resistance analysis (using 5-700 mA current limits)
  - `C3_linear_XXX/` - C3 capacitance analysis
  - `R3_linear_XXX/` - R3 resistance analysis (using 5-700 mA current limits)
  - `tafel_700ma_XXX/` - Tafel slope analysis
- **Comparison graphs**: Created in `AEMs/comparisons_474_499_505/`
  - `ohmic_resistance_time_evolution_comparison.png` (R0 q vs Time)
  - `tafel_slopes_time_evolution_comparison.png`
  - `c1_time_evolution_comparison.png`
  - `r2_time_evolution_comparison.png` (with 5-700 mA limits)
  - `r3_time_evolution_comparison.png` (with 5-700 mA limits)
  - `all_resistances_q_time_evolution_comparison.png` (R0, R2, R3 combined)

### Key Configuration
- **R2 and R3**: Use 5-700 mA current range (same as Tafel analysis)
- **C2 and C3**: Use 10 mA minimum, no upper limit
- **R0**: Uses its own script with separate configuration
- **Tafel**: Uses only 1/R1, current range 5-700 mA

---

## 🚀 Quick Start for New Session

### 1. Clone the Repository
```bash
cd /path/to/your/workspace
git clone https://github.com/jaroslav-herman/others-tests.git
cd others-tests
git checkout main
git pull origin main
```

### 2. Navigate to AEMs Directory
```bash
cd AEMs
```

### 3. Verify Data Files Exist
Each sample folder should contain:
```
sample_474/474_fit_export.csv
sample_499/499_fit_export.csv
sample_505/505_fit_export.csv
```

If missing, ensure the CSV exports from eisyFIT are in the correct locations.

---

## 📁 File Structure Overview

```
AEMs/
├── sample_474/
│   ├── 474_fit_export.csv          # Raw eisyFIT export
│   ├── c1_linear_474/              # C1 analysis results
│   ├── r0_linear_474/              # R0 analysis results
│   ├── C2_linear_474/              # C2 analysis results
│   ├── R2_linear_474/              # R2 analysis results (5-700 mA)
│   ├── C3_linear_474/              # C3 analysis results
│   ├── R3_linear_474/              # R3 analysis results (5-700 mA)
│   └── tafel_700ma_474/            # Tafel analysis results
├── sample_499/
│   └── ... (same structure as 474)
├── sample_505/
│   └── ... (same structure as 474)
├── comparisons_474_499_505/       # Cross-sample comparison graphs
├── process_eis_data.py             # Primary EIS processing script
├── c1_linear_fit_analysis.py       # C1 linear fit analysis
├── r0_linear_fit_analysis.py       # R0 linear fit analysis
├── c2_r2_c3_r3_linear_fit_analysis.py  # C2, R2, C3, R3 analysis
├── tafel_analysis_all_samples.py   # Tafel slope analysis
├── AEM_EIS_FITTING_GUIDE.md        # AEM-specific documentation
└── LOCAL_ANALYSIS_GUIDE.md          # This file
```

---

## 🔧 Processing Workflow

### Standard EIS Processing (for new data)
```bash
# Run primary processing for a sample
python process_eis_data.py
# Output: processed_results/ folder with standard plots
```

### Dedicated Linear Fit Analysis

#### For C1 Parameter
```bash
# Edit c1_linear_fit_analysis.py line 23
SAMPLES = ['474', '498', '499', '505']  # Add new sample IDs here

# Run analysis
python c1_linear_fit_analysis.py
# Output: sample_XXX/c1_linear_XXX/ folders
```

#### For R0 Parameter
```bash
# Edit r0_linear_fit_analysis.py line 23
SAMPLES = ['474', '498', '499', '505']

# Run analysis
python r0_linear_fit_analysis.py
# Output: sample_XXX/r0_linear_XXX/ folders
```

#### For C2, R2, C3, R3 Parameters
```bash
# Edit c2_r2_c3_r3_linear_fit_analysis.py line 27
SAMPLES = ['474', '498', '499', '505']

# Note: R2 and R3 use 5-700 mA current limits (same as Tafel)
# C2 and C3 use 10 mA minimum, no upper limit

# Run analysis
python c2_r2_c3_r3_linear_fit_analysis.py
# Output: sample_XXX/{C2,R2,C3,R3}_linear_XXX/ folders
```

#### For Tafel Analysis
```bash
# Edit tafel_analysis_all_samples.py around line 419
# Add new sample entry:
{'id': 'NEW_SAMPLE', 'file': 'sample_NEW_SAMPLE/NEW_SAMPLE_fit_export.csv'}

# Run analysis
python tafel_analysis_all_samples.py
# Output: sample_XXX/tafel_700ma_XXX/ folders
```

### Move Output Folders to Sample Directories
```bash
# After running c2_r2_c3_r3_linear_fit_analysis.py, move folders:
mv C2_linear_474 sample_474/
mv R2_linear_474 sample_474/
mv C3_linear_474 sample_474/
mv R3_linear_474 sample_474/

# Repeat for other samples
mv C2_linear_499 sample_499/
mv R2_linear_499 sample_499/
# ... etc
```

---

## 📊 Creating Comparison Graphs

### For R0, R2, R3 Time Evolution Comparisons

Create a Python script in `AEMs/comparisons_474_499_505/`:

```python
#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Sample names from Google Sheet
sample_names = {
    '474': 'VI_Ni_on_Ni_PTL',
    '499': 'V_Ni90nm(100)_on_etched_piperion',
    '505': 'V_Ni90nm(100)_non-etched_piperion'
}

colors = {'474': 'blue', '499': 'orange', '505': 'green'}
markers = {'474': 'o', '499': 's', '505': '^'}

# R2 comparison
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for sample_id in ['474', '499', '505']:
    df = pd.read_csv(f'../sample_{sample_id}/R2_linear_{sample_id}/{sample_id}_R2_fit_summary.csv')
    label = f'{sample_id} ({sample_names[sample_id]})'
    ax.plot(df['time'], df['q'], marker=markers[sample_id], color=colors[sample_id],
            linewidth=2, markersize=8, label=label)

ax.set_xlabel('Time')
ax.set_ylabel('Intercept q (Ohm)')
ax.set_title('R2: Time Evolution of Intercept q')
ax.grid(True, which='both', linestyle='--', alpha=0.3)
ax.legend()
plt.savefig('r2_time_evolution_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# R3 comparison (same pattern)
# ...

# Combined R0, R2, R3 comparison
fig, axes = plt.subplots(3, 1, figsize=(10, 15), sharex=True)
for idx, param in enumerate(['R0', 'R2', 'R3']):
    ax = axes[idx]
    dir_prefix = 'r0' if param == 'R0' else param
    for sample_id in ['474', '499', '505']:
        df = pd.read_csv(f'../sample_{sample_id}/{dir_prefix}_linear_{sample_id}/{sample_id}_{param}_fit_summary.csv')
        label = f'{sample_id} ({sample_names[sample_id]})'
        ax.plot(df['time'], df['q'], marker=markers[sample_id], color=colors[sample_id],
                linewidth=2, markersize=8, label=label)
    ax.set_ylabel(f'Intercept q (Ohm)')
    ax.set_title(f'{param} intercept vs Time')
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend()
axes[-1].set_xlabel('Time')
plt.tight_layout()
plt.savefig('all_resistances_q_time_evolution_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
```

---

## 📚 Reference Documentation

### Primary Documentation Files
1. **`AGENTS.md`** (repository root) - General project preferences and EIS processing overview
2. **`AEMs/AEM_EIS_FITTING_GUIDE.md`** - Comprehensive AEM-specific fitting guide

### Key Information in AEM_EIS_FITTING_GUIDE.md
- Primary workflow with `process_eis_data.py`
- Dedicated analysis scripts and setup
- **Parameter-specific current limits** (critical for R2/R3)
- Analysis methodology (linear fit pattern, Tafel, outliers)
- Column distinction (`Time` vs `time/s`)
- Sample naming from Google Sheet
- Folder structure conventions
- Output file descriptions

---

## ⚙️ Configuration Summary

### Current Limits (Critical!)

| Parameter | Script | Current Range | Notes |
|-----------|--------|---------------|-------|
| R0 | `r0_linear_fit_analysis.py` | 10 mA min, no max | Separate configuration |
| R1 | `tafel_analysis_all_samples.py` | 5-700 mA | Uses 1/R1 for Tafel |
| R2 | `c2_r2_c3_r3_linear_fit_analysis.py` | **5-700 mA** | Same as Tafel |
| R3 | `c2_r2_c3_r3_linear_fit_analysis.py` | **5-700 mA** | Same as Tafel |
| C1 | `c1_linear_fit_analysis.py` | 10 mA min, no max | Standard |
| C2 | `c2_r2_c3_r3_linear_fit_analysis.py` | 10 mA min, no max | Standard |
| C3 | `c2_r2_c3_r3_r3_linear_fit_analysis.py` | 10 mA min, no max | Standard |

### Fit Configuration (All Scripts)
- **Fit range**: Middle 60% of data points (20%-80%)
- **Outlier Z-score**: 2.5
- **Short circuit correction**: Applied to all analyses

### Tafel Configuration
- **Uses**: Only reciprocal value of R1 (1/R1)
- **Fit equation**: `1/R1 = k * I + q` (forced zero intercept)
- **Tafel slope**: `2.3 / k`

---

## 🎯 Google Sheets Reference

### Sample Names
Use the Google Sheets file `electrolyzer_samples`:
- **ID**: `1ycoCdaol3zYWx8PDTvrI30eZV0nuC7ooFpEvz9qOlds`
- **URL**: https://docs.google.com/spreadsheets/d/1ycoCdaol3zYWx8PDTvrI30eZV0nuC7ooFpEvz9qOlds/edit

### Sample Information
| Sample Number | Sample Name | Type |
|---------------|-------------|------|
| 474 | VI_Ni_on_Ni_PTL | AEM |
| 499 | V_Ni90nm(100)_on_etched_piperion | AEM |
| 505 | V_Ni90nm(100)_non-etched_piperion | AEM |

### Legend Format
Always use: `sample_number (sample_name)`
Example: `474 (VI_Ni_on_Ni_PTL)`

---

## 📝 Column Usage Guide

### eisyFIT CSV Export Columns

| Column | Description | Usage |
|--------|-------------|-------|
| `Time` | Time evolution identifier | **Use for time evolution plots** |
| `time/s` | Individual measurement timestamp | Do NOT use for time evolution |
| `I_mA` | Current in mA | Primary x-axis for fits |
| `R0` | Ohmic resistance | Parameter for linear fit |
| `R1` | Charge transfer resistance | Used for Tafel (1/R1) |
| `R2` | Additional resistance | Parameter for linear fit |
| `R3` | Additional resistance | Parameter for linear fit |
| `C1` | Capacitance | Parameter for linear fit |
| `C2` | Capacitance | Parameter for linear fit |
| `C3` | Capacitance | Parameter for linear fit |
| `C4` | Capacitance | Parameter for linear fit |
| Various tau | Time constants | Available for analysis |

---

## 🔄 Workflow Checklist

### For New Samples
- [ ] Add sample ID to `SAMPLES` list in all analysis scripts
- [ ] Ensure `sample_XXX/XXX_fit_export.csv` exists
- [ ] Run `process_eis_data.py` for standard processing
- [ ] Run `c1_linear_fit_analysis.py`
- [ ] Run `r0_linear_fit_analysis.py`
- [ ] Run `c2_r2_c3_r3_linear_fit_analysis.py`
- [ ] Run `tafel_analysis_all_samples.py`
- [ ] Move output folders to `sample_XXX/` directory
- [ ] Push all changes to main branch

### For Comparison Graphs
- [ ] Create comparison folder (e.g., `comparisons_474_499_505/`)
- [ ] Use `Time` column (capital T) for x-axis
- [ ] Use sample names from Google Sheet in legends
- [ ] Format: `sample_number (sample_name)`
- [ ] Push comparison graphs to main branch

---

## 📞 Quick Reference Commands

```bash
# Navigate to AEMs directory
cd /workspace/github__jaroslav-herman__others-tests/AEMs

# Run all analyses for a new sample (after adding to SAMPLES lists)
python process_eis_data.py
python c1_linear_fit_analysis.py
python r0_linear_fit_analysis.py
python c2_r2_c3_r3_linear_fit_analysis.py
python tafel_analysis_all_samples.py

# Move output folders (example for sample 506)
mv C2_linear_506 sample_506/
mv R2_linear_506 sample_506/
mv C3_linear_506 sample_506/
mv R3_linear_506 sample_506/
mv c1_linear_506 sample_506/
mv r0_linear_506 sample_506/
mv tafel_700ma_506 sample_506/

# Commit and push
git add -A
git commit -m "Add analysis for sample 506"
git push origin main

# Create comparison folder
mkdir -p comparisons_474_499_505
cd comparisons_474_499_505
# ... run comparison script ...
cd ..
git add -A
git commit -m "Add comparison graphs"
git push origin main
```

---

## 🎯 Important Notes

1. **Current Limits for R2/R3**: These MUST use 5-700 mA range, same as Tafel analysis. This is configured in `c2_r2_c3_r3_linear_fit_analysis.py` via the `PARAM_CURRENT_LIMITS` dictionary.

2. **R0 Unaffected**: R0 analysis uses `r0_linear_fit_analysis.py` with its own current limits and is NOT affected by R2/R3 settings.

3. **Time Column**: Always use `Time` (capital T) for time evolution plots, not `time/s`.

4. **Tafel Uses 1/R1 Only**: Never use R1 directly for Tafel calculations; always use the reciprocal (1/R1).

5. **Push to Main**: Always push changes to main branch after processing so users can download results.

6. **GitHub Links**: When providing graphs, use direct GitHub blob URLs:
   ```
   https://github.com/jaroslav-herman/others-tests/blob/main/AEMs/path/to/graph.png
   ```

---

## 📖 See Also

- [`AGENTS.md`](../AGENTS.md) - General project preferences
- [`AEM_EIS_FITTING_GUIDE.md`](AEM_EIS_FITTING_GUIDE.md) - AEM-specific fitting details
