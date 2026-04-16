"""
Overnight meta-sweep: runs lgbm_sweep.py across a grid of horizon /
exit_mode / tp_pct / trail_pct combinations and collects results into
a single CSV.

Usage:
    python meta_sweep.py                     # full grid
    python meta_sweep.py --workers 4         # parallel fold workers per run
    python meta_sweep.py --dry-run           # print grid without running
"""

import argparse
import csv
import itertools
import os
import subprocess
import sys
import time

import pandas as pd

# ── Grid definition ────────────────────────────────────────────────────────────

HORIZONS   = [1, 2, 3, 5, 8, 10, 15]
TP_PCTS    = [0.1, 0.2, 0.3, 0.5]
TRAIL_PCTS = [0.0, 0.3, 0.5, 1.0]

def build_grid() -> list[dict]:
    runs = []

    # Fixed exit — no TP or trail
    for h in HORIZONS:
        runs.append({"horizon": h, "exit_mode": "fixed",
                     "tp_pct": None, "trail_pct": None})

    # touch_tp — every combo of tp × trail
    for h, tp, tr in itertools.product(HORIZONS, TP_PCTS, TRAIL_PCTS):
        runs.append({"horizon": h, "exit_mode": "touch_tp",
                     "tp_pct": tp, "trail_pct": tr if tr > 0 else None})

    return runs


def run_tag(cfg: dict) -> str:
    h  = cfg["horizon"]
    em = cfg["exit_mode"]
    tp = cfg["tp_pct"]
    tr = cfg["trail_pct"]
    parts = [f"h{h}", em]
    if tp  is not None: parts.append(f"tp{tp}")
    if tr  is not None: parts.append(f"tr{tr}")
    return "_".join(parts)


# ── Per-run execution ──────────────────────────────────────────────────────────

def run_one(cfg: dict, workers: int, results_dir: str) -> dict | None:
    """
    Invoke lgbm_sweep.py as a subprocess with the given config.
    Returns a summary dict on success, None on failure.
    """
    tag = run_tag(cfg)
    cmd = [
        sys.executable, "lgbm_sweep.py",
        "--tag",     f"meta_{tag}",
        "--horizon", str(cfg["horizon"]),
        "--exit-mode", cfg["exit_mode"],
        "--workers", str(workers),
    ]
    if cfg["tp_pct"]    is not None: cmd += ["--tp-pct",    str(cfg["tp_pct"])]
    if cfg["trail_pct"] is not None: cmd += ["--trail-pct", str(cfg["trail_pct"])]
    if cfg.get("parquet") is not None: cmd += ["--parquet", cfg["parquet"]]
    if cfg.get("label")   is not None: cmd += ["--label",   cfg["label"]]

    t0 = time.time()
    result = subprocess.run(
        cmd,
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  [FAILED in {elapsed:.0f}s]")
        print(result.stderr[-2000:])
        return None

    # Read the per-fold summary CSV written by lgbm_sweep
    summary_path = os.path.join(results_dir, f"lgbm_meta_{tag}_summary.csv")
    if not os.path.exists(summary_path):
        print(f"  [no summary CSV found at {summary_path}]")
        return None

    df = pd.read_csv(summary_path)
    # Exclude 0-trade folds from median (they're dead-market periods, not failures)
    active = df[df["n_trades"] > 0]

    return {
        "tag":              f"meta_{tag}",
        "horizon":          cfg["horizon"],
        "exit_mode":        cfg["exit_mode"],
        "tp_pct":           cfg["tp_pct"]    if cfg["tp_pct"]    is not None else "",
        "trail_pct":        cfg["trail_pct"] if cfg["trail_pct"] is not None else "",
        "n_folds":          len(df),
        "folds_with_trades": len(active),
        "folds_positive":   int((df["mean_pnl_pct"] > 0).sum()),
        "median_pnl_pct":   round(active["mean_pnl_pct"].median(), 4) if len(active) else 0,
        "median_sharpe":    round(active["sharpe"].median(),        4) if len(active) else 0,
        "median_auc":       round(df["auc"].median(),               4),
        "median_win_rate":  round(active["win_rate"].median(),       4) if len(active) else 0,
        "elapsed_s":        round(elapsed),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",  default=4,    type=int,
                        help="Fold-level parallel workers passed to lgbm_sweep (default: 4)")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Print the grid and exit without running anything")
    parser.add_argument("--parquet",  default=None,
                        help="Override parquet path (default: from config.json)")
    parser.add_argument("--label",    default=None,
                        help="Override label column (default: from config.json)")
    args = parser.parse_args()

    import config
    results_dir = config.RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)

    grid = build_grid()
    master_path = os.path.join(results_dir, "meta_sweep_results.csv")

    # Inject parquet/label overrides into every grid entry
    for entry in grid:
        if args.parquet: entry["parquet"] = args.parquet
        if args.label:   entry["label"]   = args.label

    print(f"Grid size : {len(grid)} runs")
    print(f"Parquet   : {args.parquet or '(from config)'}")
    print(f"Label     : {args.label   or '(from config)'}")
    print(f"Results   : {master_path}")
    print(f"Workers   : {args.workers} per run\n")

    if args.dry_run:
        for i, cfg in enumerate(grid):
            print(f"  {i+1:3d}  {run_tag(cfg)}")
        sys.exit(0)

    # Resume: skip tags already in master CSV
    completed_tags: set[str] = set()
    if os.path.exists(master_path):
        existing = pd.read_csv(master_path)
        completed_tags = set(existing["tag"].tolist())
        print(f"Resuming — {len(completed_tags)} runs already done.\n")

    fieldnames = [
        "tag", "horizon", "exit_mode", "tp_pct", "trail_pct",
        "n_folds", "folds_with_trades", "folds_positive",
        "median_pnl_pct", "median_sharpe", "median_auc",
        "median_win_rate", "elapsed_s",
    ]

    master_file = open(master_path, "a", newline="")
    writer = csv.DictWriter(master_file, fieldnames=fieldnames)
    if os.path.getsize(master_path) == 0:
        writer.writeheader()

    total   = len(grid)
    done    = 0
    skipped = 0

    for cfg in grid:
        tag = f"meta_{run_tag(cfg)}"
        done += 1

        if tag in completed_tags:
            skipped += 1
            continue

        print(f"[{done}/{total}]  {run_tag(cfg)} ...", flush=True)
        row = run_one(cfg, workers=args.workers, results_dir=results_dir)

        if row is not None:
            writer.writerow(row)
            master_file.flush()
            print(f"  pnl={row['median_pnl_pct']:+.4f}%  "
                  f"sharpe={row['median_sharpe']:.2f}  "
                  f"folds+={row['folds_positive']}/{row['n_folds']}  "
                  f"({row['elapsed_s']}s)")

    master_file.close()

    print(f"\nDone. Skipped {skipped} already-completed runs.")
    print(f"Results saved → {master_path}\n")

    # Print top 15 by median Sharpe
    results = pd.read_csv(master_path).sort_values("median_sharpe", ascending=False)
    print("── Top 15 by median Sharpe ──────────────────────────────────────")
    print(results[["tag", "horizon", "exit_mode", "tp_pct", "trail_pct",
                   "median_pnl_pct", "median_sharpe", "folds_positive",
                   "n_folds"]].head(15).to_string(index=False))
