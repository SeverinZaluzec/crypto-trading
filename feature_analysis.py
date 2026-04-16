"""
Feature analysis for the h=3 LightGBM strategy on 21 profitable symbols.

Trains a model on recent data, then shows:
  1. Feature importances (gain)
  2. Feature distributions: high-proba wins vs high-proba losses
  3. Which features are most discriminative at threshold >= 0.75

Usage:
    python feature_analysis.py
    python feature_analysis.py --symbols-file data/profitable_symbols.txt
    python feature_analysis.py --threshold 0.65 --train-days 90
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
import config

warnings.filterwarnings("ignore")

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--symbols-file", default="data/profitable_symbols.txt")
parser.add_argument("--parquet",      default=None)
parser.add_argument("--threshold",    type=float, default=0.75)
parser.add_argument("--train-days",   type=int,   default=config.LGBM_TRAIN_DAYS)
parser.add_argument("--val-days",     type=int,   default=14)
args = parser.parse_args()

PARQUET    = args.parquet or config.PARQUET
THRESHOLD  = args.threshold
TRAIN_DAYS = args.train_days
VAL_DAYS   = args.val_days
FEE_PCT    = config.LGBM_FEE_PCT
HORIZON    = config.HORIZON
fee_log    = 2 * np.log(1 + FEE_PCT)

# ── Load symbols ──────────────────────────────────────────────────────────────

with open(args.symbols_file) as f:
    symbols = [l.strip() for l in f if l.strip()]
print(f"Symbols : {len(symbols)}")
print(f"Parquet : {PARQUET}")
print(f"Horizon : {HORIZON} bars  |  threshold={THRESHOLD}  |  train_days={TRAIN_DAYS}\n")

# ── Load data ─────────────────────────────────────────────────────────────────

val_cutoff   = pd.Timestamp.now() - pd.Timedelta(days=VAL_DAYS)
train_cutoff = pd.Timestamp.now() - pd.Timedelta(days=TRAIN_DAYS)

needed = list(dict.fromkeys(FEATURE_COLS_ALL + ["label_dz", "label_fwd", "timestamp", "symbol"]))
df = pd.read_parquet(PARQUET, columns=needed,
                     filters=[("timestamp", ">=", train_cutoff)])
df = df[df["symbol"].isin(symbols)]
df = df[df["label_dz"].notna()].reset_index(drop=True)

train_df = df[df["timestamp"] <  val_cutoff]
val_df   = df[df["timestamp"] >= val_cutoff]

print(f"Train rows : {len(train_df):,}  ({train_cutoff.date()} → {val_cutoff.date()})")
print(f"Val rows   : {len(val_df):,}  ({val_cutoff.date()} → now)\n")

# ── Train model ───────────────────────────────────────────────────────────────

X_tr  = np.nan_to_num(train_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
y_tr  = train_df["label_dz"].values.astype(int)
X_val = np.nan_to_num(val_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
y_val = val_df["label_dz"].values.astype(int)

pos_rate = y_tr.mean()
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
    scale_pos_weight  = (1 - pos_rate) / (pos_rate + 1e-9),
    n_jobs            = -1,
    verbose           = -1,
)

model = lgb.LGBMClassifier(**lgb_params)
model.fit(X_tr, y_tr,
          eval_set=[(X_val, y_val)],
          callbacks=[lgb.log_evaluation(-1),
                     lgb.early_stopping(20, verbose=False)])

# ── Feature importances ───────────────────────────────────────────────────────

imp = sorted(zip(FEATURE_COLS_ALL, model.feature_importances_), key=lambda x: -x[1])
total_imp = sum(s for _, s in imp) + 1e-9

print("── Feature importances (gain) " + "─" * 40)
print(f"  {'Feature':<35s}  {'Score':>7}  {'Share':>6}")
print(f"  {'─'*35}  {'─'*7}  {'─'*6}")
for name, score in imp:
    share = score / total_imp
    bar   = "█" * int(share * 40)
    print(f"  {name:<35s}  {score:>7}  {share:>5.1%}  {bar}")

# ── Score val set ─────────────────────────────────────────────────────────────

val_proba = model.predict_proba(X_val)[:, 1]
val_df    = val_df.copy()
val_df["proba"] = val_proba

# Trades at threshold: bars where proba >= threshold and label_dz is known
high_conf = val_df[val_df["proba"] >= THRESHOLD].copy()
high_conf["win"]     = high_conf["label_dz"] == 1
high_conf["net_pnl"] = high_conf["label_fwd"] - fee_log

n_high   = len(high_conf)
n_wins   = high_conf["win"].sum()
wr       = n_wins / n_high if n_high else 0
mean_pnl = high_conf["net_pnl"].mean() if n_high else 0

print(f"\n── Val set @ threshold={THRESHOLD} " + "─" * 40)
print(f"  Bars scored  : {len(val_df):,}")
print(f"  Signals      : {n_high}  ({n_high/len(val_df):.1%} of bars)")
print(f"  Win rate     : {wr:.1%}  ({n_wins}/{n_high})")
print(f"  Mean net PnL : {np.expm1(mean_pnl)*100:+.3f}%  per trade")

if n_high < 5:
    print("\n  Not enough signals in val window for distribution analysis.")
    raise SystemExit

# ── Feature distributions: wins vs losses at high threshold ──────────────────

wins   = high_conf[high_conf["win"] == True]
losses = high_conf[high_conf["win"] == False]

print(f"\n── Feature distributions at proba>={THRESHOLD}  "
      f"(wins={len(wins)}  losses={len(losses)}) " + "─" * 20)
print(f"  {'Feature':<35s}  {'Win mean':>10}  {'Loss mean':>10}  "
      f"{'Diff':>8}  {'p-value':>8}")
print(f"  {'─'*35}  {'─'*10}  {'─'*10}  {'─'*8}  {'─'*8}")

rows = []
for feat in FEATURE_COLS_ALL:
    w = wins[feat].dropna().values
    l = losses[feat].dropna().values
    if len(w) < 2 or len(l) < 2:
        continue
    wm, lm = w.mean(), l.mean()
    diff   = wm - lm
    # Mann-Whitney U (non-parametric, robust to non-normality)
    _, pval = stats.mannwhitneyu(w, l, alternative="two-sided")
    rows.append((feat, wm, lm, diff, pval))

# Sort by absolute difference (most discriminative first)
rows.sort(key=lambda x: -abs(x[3]))
for feat, wm, lm, diff, pval in rows:
    sig = "**" if pval < 0.05 else ("*" if pval < 0.1 else "  ")
    print(f"  {feat:<35s}  {wm:>10.4f}  {lm:>10.4f}  {diff:>+8.4f}  {pval:>8.4f} {sig}")

# ── Proba calibration check ───────────────────────────────────────────────────

print(f"\n── Proba calibration (val set) " + "─" * 40)
bins = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.01]
labels = ["0.40-0.50","0.50-0.55","0.55-0.60","0.60-0.65","0.65-0.70","0.70-0.75","0.75-0.80","0.80+"]
val_df["proba_bin"] = pd.cut(val_df["proba"], bins=bins, labels=labels, right=False)
cal = val_df.groupby("proba_bin", observed=True).agg(
    n       = ("label_dz", "count"),
    actual_wr = ("label_dz", "mean"),
).reset_index()
print(f"  {'Proba bin':<12}  {'N':>6}  {'Actual WR':>10}")
print(f"  {'─'*12}  {'─'*6}  {'─'*10}")
for _, row in cal.iterrows():
    if row["n"] > 0:
        print(f"  {str(row['proba_bin']):<12}  {int(row['n']):>6}  {row['actual_wr']:>10.1%}")

print("\nDone.")
