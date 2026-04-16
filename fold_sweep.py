"""
Full walk-forward sweep for the h=60 TCN model.

Trains a fresh model on each fold, runs a threshold sweep simulation on the
test window, and saves incremental results after every fold so a crash
doesn't lose progress.

Results written to:
  results/sweep_fold_results.csv   — one row per (fold, threshold)
  results/sweep_summary.csv        — best-threshold row per fold
  results/sweep_models/fold_XX.pt  — model checkpoint per fold

Resume: already-saved folds are skipped automatically.

Usage:
    python fold_sweep.py
"""

import os
import argparse
import torch
import pandas as pd
from tqdm import tqdm

from walk_forward import WalkForwardSplitter, Fold
from train import train_fold, predict_proba
from simulator import sweep_threshold
from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL
import config

# ── Args ────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--parquet",  default=None)
parser.add_argument("--tag",      default=None)
parser.add_argument("--label",    default=None, choices=["label", "label_dz"])
parser.add_argument("--fee-pct",  type=float, default=None,
                    help="Taker fee per side for simulation (default: config fee_pct)")
parser.add_argument("--top-n",    type=int, default=None,
                    help="Limit to top N most-traded symbols (overrides config)")
parser.add_argument("--horizon",  type=int, default=None,
                    help="Exit horizon in bars for simulation (default: config horizon)")
args = parser.parse_args()

# ── Config ──────────────────────────────────────────────────────────────────────

PARQUET            = args.parquet or config.PARQUET
CUTOFF             = config.CUTOFF
SEQ_LEN            = config.FOLD_SEQ_LEN
EPOCHS             = config.FOLD_EPOCHS
RESULTS_DIR        = config.RESULTS_DIR
TOP_N_MARKETS      = args.top_n if args.top_n is not None else config.TOP_N_MARKETS
HORIZON            = args.horizon if args.horizon is not None else config.HORIZON
MAX_TRADES_PER_DAY = config.MAX_TRADES_PER_DAY or None
USE_LABEL          = args.label or config.LABEL
FEE_PCT            = args.fee_pct if args.fee_pct is not None else config.LGBM_FEE_PCT
TAG                = args.tag or os.path.splitext(os.path.basename(PARQUET))[0]
MODEL_DIR          = os.path.join(RESULTS_DIR, f"tcn_{TAG}_models")

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load fold dates without loading full dataset ─────────────────────────────────

print(f"Parquet    : {PARQUET}")
print(f"Tag        : tcn_{TAG}")
print(f"Label      : {USE_LABEL}")
print(f"Horizon    : {HORIZON} bars")
print(f"Fee/side   : {FEE_PCT:.4f}  ({FEE_PCT*100:.2f}%)")
print(f"Top N      : {TOP_N_MARKETS or 'all'}\n")

print("Reading timestamps to build fold schedule...")
ts = pd.read_parquet(PARQUET, columns=["timestamp", "symbol"])
ts = ts[ts["timestamp"] >= CUTOFF]
t_min, t_max = ts["timestamp"].min(), ts["timestamp"].max()

if TOP_N_MARKETS is not None:
    top_symbols = (
        ts.groupby("symbol").size()
        .sort_values(ascending=False)
        .head(TOP_N_MARKETS)
        .index.tolist()
    )
    print(f"Keeping top {TOP_N_MARKETS} markets ({ts['symbol'].nunique()} total)")
else:
    top_symbols = None

del ts

splitter   = WalkForwardSplitter(
    train_days=config.LGBM_TRAIN_DAYS,
    test_days=config.LGBM_TEST_DAYS,
)
fold_dates = list(splitter.iter_dates(t_min, t_max))
n_folds    = len(fold_dates)
print(f"Total folds: {n_folds}  ({t_min:%Y-%m-%d} → {t_max:%Y-%m-%d})\n")

# ── Resume: load existing results if present ────────────────────────────────────

detail_path  = os.path.join(RESULTS_DIR, f"tcn_{TAG}_fold_results.csv")
summary_path = os.path.join(RESULTS_DIR, f"tcn_{TAG}_summary.csv")

if os.path.exists(detail_path):
    existing = pd.read_csv(detail_path)
    done_folds = set(existing["fold_idx"].unique())
    detail_rows = existing.to_dict("records")
    print(f"Resuming — {len(done_folds)} folds already complete.\n")
else:
    done_folds  = set()
    detail_rows = []

# ── Main sweep ──────────────────────────────────────────────────────────────────

for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(
    tqdm(fold_dates, desc="Folds", unit="fold")
):
    if fold_idx in done_folds:
        continue

    model_path = os.path.join(MODEL_DIR, f"fold_{fold_idx:02d}.pt")

    tqdm.write(
        f"\nFold {fold_idx+1}/{n_folds}: "
        f"train {train_start:%Y-%m-%d}→{train_end:%Y-%m-%d}  "
        f"test {test_start:%Y-%m-%d}→{test_end:%Y-%m-%d}"
    )

    needed_cols = list(dict.fromkeys(
        FEATURE_COLS_ALL + [LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL,
                            "timestamp", "symbol", "close"]
    ))
    train_df = pd.read_parquet(PARQUET, columns=needed_cols, filters=[
        ("timestamp", ">=", train_start), ("timestamp", "<", train_end)
    ])
    test_df = pd.read_parquet(PARQUET, columns=needed_cols, filters=[
        ("timestamp", ">=", test_start), ("timestamp", "<", test_end)
    ])

    if top_symbols is not None:
        train_df = train_df[train_df["symbol"].isin(top_symbols)]
        test_df  = test_df[test_df["symbol"].isin(top_symbols)]

    if len(train_df) == 0 or len(test_df) == 0:
        tqdm.write(f"  Skipping fold {fold_idx} — empty split.")
        continue

    # Train
    model, history = train_fold(
        train_df, test_df,
        label_col=USE_LABEL,
        seq_len=SEQ_LEN,
        epochs=EPOCHS,
        verbose=True,
    )

    # Save checkpoint
    torch.save(model.state_dict(), model_path)

    # Attach probas
    test_df = test_df.copy()
    test_df["proba"] = predict_proba(model, test_df, seq_len=SEQ_LEN)

    # Threshold sweep
    sweep = sweep_threshold(test_df, horizon=HORIZON,
                            max_trades_per_day=MAX_TRADES_PER_DAY,
                            fee_pct=FEE_PCT)

    best_ep = max(range(len(history["val_precision"])),
                  key=lambda i: history["val_precision"][i])

    for _, row in sweep.iterrows():
        detail_rows.append({
            "fold_idx":       fold_idx,
            "train_start":    train_start.date(),
            "train_end":      train_end.date(),
            "test_start":     test_start.date(),
            "test_end":       test_end.date(),
            "best_val_prec":  history["val_precision"][best_ep],
            "best_val_f1":    history["val_f1"][best_ep],
            **row.to_dict(),
        })

    # Save incrementally after every fold
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(detail_path, index=False)

    # Summary: best threshold per fold by mean_pnl_pct
    summary = (
        detail_df.sort_values("mean_pnl_pct", ascending=False)
        .groupby("fold_idx").first().reset_index()
    )
    summary.to_csv(summary_path, index=False)

    tqdm.write(
        f"  val_prec={history['val_precision'][best_ep]:.3f}  "
        f"best_return={sweep['total_return_pct'].max():.1f}%  "
        f"best_thresh={sweep.loc[sweep['total_return_pct'].idxmax(), 'threshold']:.2f}"
    )

    # Free memory
    del train_df, test_df, model

# ── Final summary ────────────────────────────────────────────────────────────────

print("\n── TCN sweep complete ──────────────────────────────────────────────")
summary = pd.read_csv(summary_path)
print(summary[["fold_idx", "test_start", "test_end", "best_val_prec",
               "threshold", "mean_pnl_pct", "sharpe", "win_rate",
               "n_trades"]].to_string(index=False))

print(f"\nMedian mean_pnl_pct: {summary['mean_pnl_pct'].median():+.3f}%")
print(f"Folds with pnl > 0:  {(summary['mean_pnl_pct'] > 0).sum()}/{len(summary)}")
print(f"Median Sharpe:       {summary['sharpe'].median():.2f}")
print(f"\nResults → {detail_path}")
print(f"Summary → {summary_path}")
