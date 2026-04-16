"""
Walk-forward feature analysis — same folds as lgbm_sweep.

Per fold:
  - Trains a LightGBM model on the train window
  - Scores the test window
  - Records feature importances, calibration, and win/loss feature means

Summary across folds:
  - Feature importance rank stability
  - Win rate at threshold per fold
  - Which features significantly separate wins from losses consistently

Usage:
    python feature_analysis_folds.py --symbols-file data/profitable_symbols.txt
    python feature_analysis_folds.py --threshold 0.65
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS_ALL
from walk_forward import WalkForwardSplitter
import config

warnings.filterwarnings("ignore")

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--symbols-file", default="data/profitable_symbols.txt")
parser.add_argument("--parquet",      default=None)
parser.add_argument("--threshold",    type=float, default=0.75)
args = parser.parse_args()

PARQUET    = args.parquet or config.PARQUET
THRESHOLD  = args.threshold
FEE_PCT    = config.LGBM_FEE_PCT
HORIZON    = config.HORIZON
fee_log    = 2 * np.log(1 + FEE_PCT)

CALIB_BINS   = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.01]
CALIB_LABELS = ["0.40-0.50","0.50-0.55","0.55-0.60","0.60-0.65",
                "0.65-0.70","0.70-0.75","0.75-0.80","0.80+"]

# ── Load symbols ──────────────────────────────────────────────────────────────

with open(args.symbols_file) as f:
    symbols = [l.strip() for l in f if l.strip()]
print(f"Symbols : {len(symbols)}")
print(f"Parquet : {PARQUET}")
print(f"Horizon : {HORIZON} bars  |  threshold={THRESHOLD}\n")

# ── Load full dataset ─────────────────────────────────────────────────────────

needed = list(dict.fromkeys(FEATURE_COLS_ALL + ["label_dz", "label_fwd", "timestamp", "symbol"]))
cutoff = config.CUTOFF
df = pd.read_parquet(PARQUET, columns=needed,
                     filters=[("timestamp", ">=", cutoff)])
df = df[df["symbol"].isin(symbols)].reset_index(drop=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])

t_min = df["timestamp"].min()
t_max = df["timestamp"].max()
print(f"Loaded {len(df):,} rows  ({t_min:%Y-%m-%d} → {t_max:%Y-%m-%d})\n")

# ── Walk-forward loop ─────────────────────────────────────────────────────────

splitter   = WalkForwardSplitter(train_days=config.LGBM_TRAIN_DAYS,
                                  test_days=config.LGBM_TEST_DAYS)
fold_dates = list(splitter.iter_dates(t_min, t_max))
n_folds    = len(fold_dates)
print(f"Folds: {n_folds}\n")

lgb_params = dict(
    objective         = "binary",
    metric            = "auc",
    n_estimators      = config.LGBM_N_ESTIMATORS,
    learning_rate     = config.LGBM_LEARNING_RATE,
    num_leaves        = config.LGBM_NUM_LEAVES,
    min_child_samples = 50,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.1,
    reg_lambda        = 0.1,
    n_jobs            = -1,
    verbose           = -1,
)

# Accumulators
imp_matrix   = []   # (n_folds, n_features) — raw importance scores
fold_stats   = []   # per-fold summary row
feat_diffs   = {f: [] for f in FEATURE_COLS_ALL}  # win_mean - loss_mean per fold

for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(fold_dates):
    train_mask = (df["timestamp"] >= train_start) & (df["timestamp"] < train_end)
    test_mask  = (df["timestamp"] >= test_start)  & (df["timestamp"] < test_end)

    train_df = df[train_mask & df["label_dz"].notna()].copy()
    test_df  = df[test_mask  & df["label_dz"].notna()].copy()

    if len(train_df) < 100 or len(test_df) < 20:
        print(f"  Fold {fold_idx+1}: skipping (train={len(train_df)}, test={len(test_df)})")
        continue

    X_tr  = np.nan_to_num(train_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr  = train_df["label_dz"].values.astype(int)
    X_te  = np.nan_to_num(test_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_te  = test_df["label_dz"].values.astype(int)

    pos_rate = y_tr.mean()
    model = lgb.LGBMClassifier(**lgb_params,
                                scale_pos_weight=(1-pos_rate)/(pos_rate+1e-9))
    model.fit(X_tr, y_tr,
              eval_set=[(X_te, y_te)],
              callbacks=[lgb.early_stopping(20, verbose=False),
                         lgb.log_evaluation(-1)])

    imp_matrix.append(model.feature_importances_.copy())

    proba  = model.predict_proba(pd.DataFrame(X_te, columns=FEATURE_COLS_ALL))[:, 1]
    test_df = test_df.copy()
    test_df["proba"] = proba

    # Calibration
    test_df["proba_bin"] = pd.cut(test_df["proba"], bins=CALIB_BINS,
                                   labels=CALIB_LABELS, right=False)
    cal = test_df.groupby("proba_bin", observed=True)["label_dz"].agg(
        n="count", wr="mean"
    )

    # Signals at threshold
    signals = test_df[test_df["proba"] >= THRESHOLD]
    n_sig   = len(signals)
    wr_th   = signals["label_dz"].mean() if n_sig > 0 else np.nan
    net_pnl = (signals["label_fwd"] - fee_log).mean() if n_sig > 0 else np.nan

    # Calibration slope: correlation between bin midpoint and WR
    cal_valid = cal[cal["n"] >= 5]
    if len(cal_valid) >= 3:
        midpoints = [float(b.split("-")[0].replace("0.80+","0.825"))
                     for b in cal_valid.index.astype(str)]
        cal_slope_r, _ = stats.pearsonr(midpoints, cal_valid["wr"].values)
    else:
        cal_slope_r = np.nan

    fold_stats.append({
        "fold":       fold_idx,
        "test_start": test_start.date(),
        "test_end":   test_end.date(),
        "n_signals":  n_sig,
        "wr_at_th":   wr_th,
        "net_pnl":    np.expm1(net_pnl)*100 if not pd.isna(net_pnl) else np.nan,
        "cal_slope":  cal_slope_r,
    })

    # Feature win/loss difference
    wins   = signals[signals["label_dz"] == 1]
    losses = signals[signals["label_dz"] == 0]
    if len(wins) >= 2 and len(losses) >= 2:
        for feat in FEATURE_COLS_ALL:
            diff = wins[feat].mean() - losses[feat].mean()
            feat_diffs[feat].append(diff)

    # Per-fold calibration line (compact)
    cal_str = "  ".join(
        f"{b}:{row['wr']:.0%}(n={int(row['n'])})"
        for b, row in cal[cal["n"] >= 5].iterrows()
    )
    print(f"  Fold {fold_idx+1}/{n_folds}  {test_start:%m/%d}→{test_end:%m/%d}"
          f"  signals={n_sig}  WR={wr_th:.0%}" if not pd.isna(wr_th) else
          f"  Fold {fold_idx+1}/{n_folds}  {test_start:%m/%d}→{test_end:%m/%d}"
          f"  signals={n_sig}  WR=—")
    if cal_str:
        print(f"    calib: {cal_str}")

# ── Summary: fold stats ───────────────────────────────────────────────────────

stats_df = pd.DataFrame(fold_stats)
print(f"\n── Per-fold summary @ threshold={THRESHOLD} " + "─" * 40)
print(stats_df.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

active = stats_df[stats_df["n_signals"] > 0]
print(f"\n  Median WR         : {active['wr_at_th'].median():.1%}")
print(f"  Median net PnL    : {active['net_pnl'].median():+.3f}%")
print(f"  Folds with signal : {len(active)}/{len(stats_df)}")
print(f"  Folds WR > 50%    : {(active['wr_at_th'] > 0.5).sum()}/{len(active)}")
print(f"  Median cal slope  : {stats_df['cal_slope'].median():.3f}  (1.0 = perfect)")

# ── Summary: feature importance stability ─────────────────────────────────────

if imp_matrix:
    imp_arr   = np.array(imp_matrix, dtype=float)   # (n_valid_folds, n_features)
    imp_mean  = imp_arr.mean(axis=0)
    imp_std   = imp_arr.std(axis=0)
    total_imp = imp_mean.sum() + 1e-9

    ranked = sorted(zip(FEATURE_COLS_ALL, imp_mean, imp_std),
                    key=lambda x: -x[1])

    print(f"\n── Feature importance across {len(imp_matrix)} folds " + "─" * 40)
    print(f"  {'Feature':<35s}  {'Mean':>7}  {'Std':>7}  {'Share':>6}  {'CV':>6}")
    print(f"  {'─'*35}  {'─'*7}  {'─'*7}  {'─'*6}  {'─'*6}")
    for feat, mean, std in ranked:
        share = mean / total_imp
        cv    = std / (mean + 1e-9)   # coefficient of variation — stability
        bar   = "█" * int(share * 30)
        print(f"  {feat:<35s}  {mean:>7.0f}  {std:>7.0f}  {share:>5.1%}  {cv:>5.2f}  {bar}")

# ── Summary: feature win/loss consistency ─────────────────────────────────────

    print(f"\n── Feature win/loss difference consistency (at threshold={THRESHOLD}) " + "─" * 20)
    print(f"  {'Feature':<35s}  {'Mean diff':>10}  {'Std diff':>9}  {'Sign cons%':>11}  {'n folds':>7}")
    print(f"  {'─'*35}  {'─'*10}  {'─'*9}  {'─'*11}  {'─'*7}")

    diff_rows = []
    for feat in FEATURE_COLS_ALL:
        diffs = feat_diffs[feat]
        if len(diffs) < 3:
            continue
        d = np.array(diffs)
        sign_cons = max((d > 0).mean(), (d < 0).mean())   # fraction same sign
        diff_rows.append((feat, d.mean(), d.std(), sign_cons, len(diffs)))

    diff_rows.sort(key=lambda x: -x[3])   # sort by sign consistency
    for feat, dmean, dstd, cons, n in diff_rows:
        print(f"  {feat:<35s}  {dmean:>+10.4f}  {dstd:>9.4f}  {cons:>10.0%}  {n:>7}")

print("\nDone.")
