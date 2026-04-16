"""
Build all datasets and Stage 1 prediction feathers needed for the two-stage sweep.

For each horizon, this script:
  1. Builds a labeled parquet (features from orderflow_h3_full, new label_dz at that horizon)
  2. Runs lgbm_sweep across the full 228-coin universe to generate Stage 1 predictions
  3. Moves both outputs into data/2stage/

Output layout:
  data/2stage/h15.parquet                   — labeled dataset, h=15, dz=0.3%
  data/2stage/h15_stage1_predictions.feather— Stage 1 predictions for market consensus
  data/2stage/h30.parquet
  data/2stage/h30_stage1_predictions.feather
  data/2stage/h60.parquet
  data/2stage/h60_stage1_predictions.feather
  data/2stage/h120.parquet
  data/2stage/h120_stage1_predictions.feather

Usage:
    python build_2stage.py
    python build_2stage.py --horizons 30 60      # build only specific horizons
    python build_2stage.py --skip-sweep          # only build parquets, skip lgbm_sweep
"""

import os
import sys
import shutil
import argparse
import subprocess

# ── Config ────────────────────────────────────────────────────────────────────

SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
SOURCE_PARQUET = os.path.join(SCRIPT_DIR, "data/orderflow_h3_full.parquet")
RESULTS_DIR    = os.path.join(SCRIPT_DIR, "results")
OUT_DIR        = os.path.join(SCRIPT_DIR, "data/2stage")

# horizon → dead-zone half-width
# DZ chosen so ~25-35% of bars are filtered out (meaningful move threshold)
HORIZON_CONFIGS = [
    # (15,  0.003),   # 15 min  — 0.3% dz  (same as h3 baseline)
    # (30,  0.005),   # 30 min  — 0.5% dz
    # (60,  0.007),   # 60 min  — 0.7% dz
    # (120, 0.010),   # 2h      — 1.0% dz
    # (240, 0.015),   # 4h      — 1.5% dz
    # (360, 0.020),   # 6h      — 2.0% dz
    (720, 0.025)
]

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--horizons",    nargs="+", type=int, default=None,
                    help="Subset of horizons to build (default: all)")
parser.add_argument("--skip-sweep",  action="store_true",
                    help="Only build parquets; skip the lgbm_sweep Stage 1 step")
parser.add_argument("--workers",     type=int, default=1,
                    help="Parallel workers for lgbm_sweep (default: 4)")
args = parser.parse_args()

selected = set(args.horizons) if args.horizons else None
configs  = [(h, dz) for h, dz in HORIZON_CONFIGS if selected is None or h in selected]

os.makedirs(OUT_DIR, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def banner(msg):
    print(f"\n{'─' * 60}")
    print(f"  {msg}")
    print(f"{'─' * 60}")

def run(cmd, **kwargs):
    print(f"\n$ {' '.join(str(c) for c in cmd)}\n")
    subprocess.run([str(c) for c in cmd], check=True, cwd=SCRIPT_DIR, **kwargs)

# ── Main loop ─────────────────────────────────────────────────────────────────

for horizon, dz_pct in configs:

    parquet_out = os.path.join(OUT_DIR, f"h{horizon}.parquet")
    feather_out = os.path.join(OUT_DIR, f"h{horizon}_stage1_predictions.feather")

    # ── Step 1: Build labeled parquet ─────────────────────────────────────────

    banner(f"STEP 1/2  —  h={horizon}  Build labeled parquet  (dz={dz_pct*100:.1f}%)")

    if os.path.exists(parquet_out):
        print(f"  Already exists, skipping: {parquet_out}")
    else:
        run([
            sys.executable, "add_long_horizon_labels.py",
            "--horizon", horizon,
            "--dz-pct",  dz_pct,
            "--source",  SOURCE_PARQUET,
            "--output",  parquet_out,
        ])

    # ── Step 2: Generate Stage 1 predictions via lgbm_sweep ───────────────────

    if args.skip_sweep:
        print(f"\n  --skip-sweep set, skipping lgbm_sweep for h={horizon}")
        continue

    banner(f"STEP 2/2  —  h={horizon}  Stage 1 lgbm_sweep across full universe")

    if os.path.exists(feather_out):
        print(f"  Already exists, skipping: {feather_out}")
        continue

    tag = f"2stage_h{horizon}"
    tmp_feather = os.path.join(RESULTS_DIR, f"lgbm_{tag}_predictions.feather")

    run([
        sys.executable, "lgbm_sweep.py",
        "--parquet",  parquet_out,
        "--tag",      tag,
        "--horizon",  horizon,
        "--label",    "label_dz",
        "--fee-pct",  0.004,
        "--workers",  args.workers,
    ])

    # Move feather into data/2stage/
    if os.path.exists(tmp_feather):
        shutil.move(tmp_feather, feather_out)
        print(f"\n  Moved feather → {feather_out}")
    else:
        print(f"\n  WARNING: expected feather not found at {tmp_feather}")

# ── Summary ───────────────────────────────────────────────────────────────────

banner("Build complete")
for horizon, dz_pct in configs:
    parquet = os.path.join(OUT_DIR, f"h{horizon}.parquet")
    feather = os.path.join(OUT_DIR, f"h{horizon}_stage1_predictions.feather")
    pq_ok  = "✓" if os.path.exists(parquet) else "✗ MISSING"
    fe_ok  = "✓" if os.path.exists(feather) else "✗ MISSING" if not args.skip_sweep else "(skipped)"
    print(f"  h={horizon:3d}  parquet {pq_ok}   feather {fe_ok}")

print(f"\nAll outputs in: {OUT_DIR}/")
print("""
Next — run stage2_sweep on a target coin:

  python stage2_sweep.py \\
    --target SOLUSD \\
    --parquet data/2stage/h30.parquet \\
    --stage1-feather data/2stage/h30_stage1_predictions.feather \\
    --horizon 30 --fee-pct 0.004
""")
