"""
Overnight test orchestrator.

Runs the full analysis pipeline in sequence, logging all output to a timestamped
log file. Continues on step failure so one broken step doesn't kill the night.

Pipeline:
  1. Build dataset_h60_dz.parquet (skipped if already exists)
  2. Feature analysis on h60_dz
  3. Regime split on h60_dz (generates per-regime parquets)
  4. LightGBM sweep — full h60_dz dataset
  5. LightGBM sweep — each regime parquet

Usage:
    python orchestrator.py
    python orchestrator.py --skip-build      # if dataset already exists
"""

import argparse
import glob
import os
import subprocess
import sys
import time
from datetime import datetime
import config

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--skip-build", action="store_true",
                    help="Skip dataset build even if parquet is missing")
args = parser.parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE          = "/home/severin/algo_trading"
EXP           = os.path.join(BASE, "experimental")
RESULTS_DIR   = config.RESULTS_DIR
REGIMES_DIR   = os.path.join(BASE, "data", "regimes")
DZ_PARQUET    = config.PARQUET
SKIP_BUILD    = args.skip_build or config.ORCHESTRATOR_SKIP_BUILD

os.makedirs(RESULTS_DIR, exist_ok=True)

timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH      = os.path.join(RESULTS_DIR, f"orchestrator_{timestamp}.log")

# ── Logging ───────────────────────────────────────────────────────────────────

log_fh = open(LOG_PATH, "w", buffering=1)

def log(msg: str):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line)
    log_fh.write(line + "\n")

STEP_COOLDOWN = 30   # seconds to wait after each step for OS to reclaim memory


def run_step(label: str, cmd: list[str], cwd: str = BASE) -> bool:
    log(f"── START: {label}")
    log(f"   cmd: {' '.join(cmd)}")
    t0 = time.time()
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.time() - t0
    if result.returncode == 0:
        log(f"── DONE:  {label}  ({elapsed/60:.1f} min)")
    else:
        log(f"── FAIL:  {label}  (exit {result.returncode}, {elapsed/60:.1f} min) — continuing")
    log(f"   cooling down {STEP_COOLDOWN}s...")
    time.sleep(STEP_COOLDOWN)
    return result.returncode == 0

results: dict[str, bool] = {}

# ── Step 1: Build dataset ─────────────────────────────────────────────────────

if os.path.exists(DZ_PARQUET):
    log(f"Step 1: SKIP — {DZ_PARQUET} already exists")
    results["build"] = True
elif SKIP_BUILD:
    log(f"Step 1: SKIP — skip_build=true (parquet missing!)")
    results["build"] = False
else:
    results["build"] = run_step(
        "Build dataset_h30_dz",
        [sys.executable, "testcode.py"],
    )

# ── Step 2: Feature analysis ──────────────────────────────────────────────────

if not os.path.exists(DZ_PARQUET):
    log("Step 2: SKIP — dataset not available")
    results["feature_analysis"] = False
else:
    results["feature_analysis"] = run_step(
        "Feature analysis (h30_dz)",
        [sys.executable, os.path.join(EXP, "feature_analysis.py"), DZ_PARQUET],
    )

# ── Step 3: Regime split ──────────────────────────────────────────────────────

if not os.path.exists(DZ_PARQUET):
    log("Step 3: SKIP — dataset not available")
    results["regime_split"] = False
else:
    results["regime_split"] = run_step(
        "Regime split (h30_dz)",
        [sys.executable, os.path.join(EXP, "split_by_regime.py"), DZ_PARQUET],
    )

# ── Step 4: LightGBM sweep — full dataset, both label variants ───────────────

if not os.path.exists(DZ_PARQUET):
    log("Step 4: SKIP — dataset not available")
    results["lgbm_full_label"]    = False
    results["lgbm_full_label_dz"] = False
else:
    results["lgbm_full_label"] = run_step(
        "LightGBM sweep (h30_dz, standard label)",
        [sys.executable, "lgbm_sweep.py",
         "--parquet", DZ_PARQUET,
         "--tag",     "h30_dz_label",
         "--label",   "label"],
    )
    results["lgbm_full_label_dz"] = run_step(
        "LightGBM sweep (h30_dz, dead-zone label)",
        [sys.executable, "lgbm_sweep.py",
         "--parquet", DZ_PARQUET,
         "--tag",     "h30_dz_label_dz",
         "--label",   "label_dz"],
    )

# ── Step 5: LightGBM sweep — per regime (standard label only) ────────────────

regime_parquets = sorted(glob.glob(os.path.join(REGIMES_DIR, "dataset_h30_dz_*.parquet")))

if not regime_parquets:
    log("Step 5: SKIP — no regime parquets found (regime split may have failed)")
    results["lgbm_regimes"] = False
else:
    log(f"Step 5: Running LightGBM sweep on {len(regime_parquets)} regime parquets")
    regime_results = []
    for pq in regime_parquets:
        base_tag = os.path.splitext(os.path.basename(pq))[0].replace("dataset_h30_dz_", "")
        for label in ["label", "label_dz"]:
            tag = f"regime_{base_tag}_{label}"
            ok = run_step(
                f"LightGBM sweep ({tag})",
                [sys.executable, "lgbm_sweep.py",
                 "--parquet", pq,
                 "--tag",     tag,
                 "--label",   label],
            )
            regime_results.append(ok)
    results["lgbm_regimes"] = all(regime_results)

# ── Step 6: Compare results ───────────────────────────────────────────────────

log("Step 6: Comparing results across all sweeps")
for col in ["mean_pnl_pct", "sharpe"]:
    run_step(
        f"Compare results ({col})",
        [sys.executable, "compare_results.py", col],
    )

# ── Summary ───────────────────────────────────────────────────────────────────

log("\n══ ORCHESTRATOR COMPLETE ══")
for step, ok in results.items():
    status = "PASS" if ok else "FAIL"
    log(f"  {status}  {step}")
log(f"\nFull log: {LOG_PATH}")

log_fh.close()
