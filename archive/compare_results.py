"""
Compare lgbm sweep results across all configurations.

Loads every lgbm_*_summary.csv in the results directory and prints a
side-by-side comparison table sorted by median of the target column.

Zero-trade folds (n_trades == 0) are excluded from all stats since they
carry no information about model performance — the model simply had no
confident predictions that fold.

Usage:
    python compare_results.py                    # default: mean_pnl_pct
    python compare_results.py sharpe
    python compare_results.py prec_at_75
    python compare_results.py win_rate
"""

import sys
import os
import glob
import numpy as np
import pandas as pd

RESULTS_DIR = "/home/severin/algo_trading/results"
COL         = sys.argv[1] if len(sys.argv) > 1 else "mean_pnl_pct"

# ── Load all summary CSVs ──────────────────────────────────────────────────────

paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "lgbm_*_summary.csv")))
if not paths:
    print(f"No lgbm_*_summary.csv files found in {RESULTS_DIR}")
    sys.exit(1)

rows = []
for path in paths:
    name = os.path.splitext(os.path.basename(path))[0]
    df   = pd.read_csv(path)

    if COL not in df.columns:
        print(f"  SKIP {name} — column '{COL}' not found")
        continue

    total_folds  = len(df)
    active       = df[df["n_trades"] > 0]   # folds where model actually traded
    n_active     = len(active)

    if n_active == 0:
        rows.append({
            "name": name, "total": total_folds, "active": 0,
            "mean": np.nan, "median": np.nan, "std": np.nan,
            "pct_pos": np.nan, "best": np.nan, "worst": np.nan,
        })
        continue

    vals = active[COL].replace([np.inf, -np.inf], np.nan).dropna()

    rows.append({
        "name":    name,
        "total":   total_folds,
        "active":  n_active,
        "mean":    vals.mean(),
        "median":  vals.median(),
        "std":     vals.std(),
        "pct_pos": (vals > 0).mean() * 100,
        "best":    vals.max(),
        "worst":   vals.min(),
    })

if not rows:
    print(f"Column '{COL}' not found in any file.")
    sys.exit(1)

results = pd.DataFrame(rows).sort_values("median", ascending=False)

# ── Print table ────────────────────────────────────────────────────────────────

# Strip common prefix/suffix for cleaner names
names = results["name"].tolist()
prefix = os.path.commonprefix(names)
clean  = [n[len(prefix):] for n in names]

name_w = max(len(n) for n in clean) + 2

print(f"\nColumn: {COL}  (zero-trade folds excluded)")
print(f"{'':>{name_w}}  {'folds':>6}  {'active':>6}  {'mean':>8}  {'median':>8}  {'std':>7}  {'%pos':>6}  {'best':>8}  {'worst':>8}")
print("─" * (name_w + 70))

for _, row in results.iterrows():
    name  = row["name"][len(prefix):]
    fmt   = lambda v, w=8: f"{v:>{w}.3f}" if pd.notna(v) else f"{'—':>{w}}"
    pct   = f"{row['pct_pos']:>6.1f}%" if pd.notna(row["pct_pos"]) else f"{'—':>7}"
    print(
        f"{name:>{name_w}}  "
        f"{int(row['total']):>6}  "
        f"{int(row['active']):>6}  "
        f"{fmt(row['mean'])}  "
        f"{fmt(row['median'])}  "
        f"{fmt(row['std'], 7)}  "
        f"{pct}  "
        f"{fmt(row['best'])}  "
        f"{fmt(row['worst'])}"
    )

print()
