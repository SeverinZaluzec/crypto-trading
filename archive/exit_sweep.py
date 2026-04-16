"""
Exit strategy sweep on saved predictions.

Loads test_df.df (predictions already attached) and sweeps:
  - exit_mode: "fixed" vs "touch_tp"
  - tp_log: 1x, 1.5x, 2x, 3x the round-trip fee hurdle (touch_tp only)
  - trail_log: None, 0.5%, 1.0% (optional trailing stop)
  - threshold: 0.40 → 0.75

No GPU needed — runs in seconds.

Usage:
    python exit_sweep.py
    python exit_sweep.py results/test_df.df   # custom path
"""

import sys
import os
import numpy as np
import pandas as pd

from dataset import FEE_RT_LOG
from simulator import sweep_threshold
import config

TAG              = os.path.splitext(os.path.basename(config.PARQUET))[0]
_default_preds   = os.path.join(config.RESULTS_DIR, f"lgbm_{TAG}_predictions.feather")
PREDICTIONS_PATH = sys.argv[1] if len(sys.argv) > 1 else _default_preds
HORIZON          = config.HORIZON
THRESHOLDS       = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

TP_MULTIPLIERS = {f"tp_{m}x": m for m in config.EXIT_TP_MULTIPLIERS}
TRAIL_CONFIGS  = {"no_trail": None}
for pct in config.EXIT_TRAIL_PCTS:
    TRAIL_CONFIGS[f"trail_{pct*100:.1f}%"] = np.log(1 + pct)

print(f"Loading {PREDICTIONS_PATH} ...")
df = pd.read_feather(PREDICTIONS_PATH)
print(f"  {len(df):,} rows  |  {df['symbol'].nunique()} symbols  |  "
      f"proba coverage: {df['proba'].notna().mean():.1%}")
print(f"  Fee hurdle (round-trip): {FEE_RT_LOG*100:.3f}% log-return\n")

all_results = []

# ── Fixed exit (no TP multiplier applies) ────────────────────────────────────
for trail_name, trail_log in TRAIL_CONFIGS.items():
    label = f"fixed + {trail_name}"
    sweep = sweep_threshold(
        df, horizon=HORIZON, thresholds=THRESHOLDS,
        exit_mode="fixed", trail_log=trail_log,
    )
    sweep.insert(0, "exit_mode", "fixed")
    sweep.insert(1, "tp_mult", "-")
    sweep.insert(2, "trail", trail_name)
    all_results.append(sweep)

    best = sweep.loc[sweep["mean_pnl_pct"].idxmax()]
    print(
        f"{label:<35}  thresh={best['threshold']:.2f}  "
        f"mean_pnl={best['mean_pnl_pct']:+.3f}%  "
        f"win={best['win_rate']:.1%}  sharpe={best['sharpe']:.2f}  "
        f"n={int(best['n_trades'])}"
    )

print()

# ── Touch TP exit (sweep TP multiplier × trail) ───────────────────────────────
for tp_name, tp_mult in TP_MULTIPLIERS.items():
    tp_log = FEE_RT_LOG * tp_mult
    for trail_name, trail_log in TRAIL_CONFIGS.items():
        label = f"touch_tp {tp_name} + {trail_name}"
        sweep = sweep_threshold(
            df, horizon=HORIZON, thresholds=THRESHOLDS,
            exit_mode="touch_tp", tp_log=tp_log, trail_log=trail_log,
        )
        sweep.insert(0, "exit_mode", "touch_tp")
        sweep.insert(1, "tp_mult", tp_name)
        sweep.insert(2, "trail", trail_name)
        all_results.append(sweep)

        best = sweep.loc[sweep["mean_pnl_pct"].idxmax()]
        print(
            f"{label:<35}  thresh={best['threshold']:.2f}  "
            f"mean_pnl={best['mean_pnl_pct']:+.3f}%  "
            f"win={best['win_rate']:.1%}  sharpe={best['sharpe']:.2f}  "
            f"n={int(best['n_trades'])}"
        )
    print()

results = pd.concat(all_results, ignore_index=True)
out_path = "/home/severin/algo_trading/results/exit_sweep.csv"
results.to_csv(out_path, index=False)
print(f"Full results saved → {out_path}")

# ── Top 10 configs by mean_pnl_pct ───────────────────────────────────────────
print("\nTop 10 configs by mean_pnl_pct:")
top = (
    results
    .sort_values("mean_pnl_pct", ascending=False)
    .head(10)
    [["exit_mode", "tp_mult", "trail", "threshold", "mean_pnl_pct", "win_rate", "sharpe", "n_trades"]]
)
print(top.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
