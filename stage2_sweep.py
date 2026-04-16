"""
Two-stage cross-asset LGBM sweep.

Stage 1: Pre-computed predictions from 228 coins (full-universe feather).
         Aggregated to a market-consensus signal at each timestamp:
           - market_bull_frac   : fraction of coins with proba > 0.5
           - market_mean_proba  : mean proba across all coins
           - market_n_coins     : number of coins with valid proba at that bar

         This "market breadth" signal captures the aggregate regime in a way
         that eth_ret_* cannot — it reflects the LGBM model's learned view of
         momentum/orderflow across the full coin universe.

Stage 2: Walk-forward LGBM on a single high-ATR target coin using:
         - Original 17 orderflow/TA features  (FEATURE_COLS_ALL)
         - 3 market consensus features from Stage 1

Usage:
    python stage2_sweep.py --target SOLUSD
    python stage2_sweep.py --target PEPEUSD --fee-pct 0.004
"""

import os
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score

from walk_forward import WalkForwardSplitter
from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL
from simulator import simulate, sweep_threshold
import config

# ── Args ─────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--target",          required=True,
                    help="Target symbol (high-ATR coin, e.g. SOLUSD, PEPEUSD)")
parser.add_argument("--stage1-feather",  default=None,
                    help="Path to Stage 1 predictions feather (default: full-universe feather)")
parser.add_argument("--parquet",         default=None,
                    help="Parquet path for target coin data (default: config.PARQUET)")
parser.add_argument("--tag",             default=None)
parser.add_argument("--horizon",         default=None, type=int)
parser.add_argument("--fee-pct",         default=None, type=float)
parser.add_argument("--max-trades-per-day", default=None, type=int)
parser.add_argument("--stage1-symbols-file", default=None,
                    help="Path to newline-separated symbol list to filter Stage 1 consensus (default: all coins)")
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────

TARGET    = args.target.upper()
PARQUET   = args.parquet   or config.PARQUET
HORIZON   = args.horizon   or config.HORIZON
FEE_PCT   = args.fee_pct   if args.fee_pct   is not None else config.LGBM_FEE_PCT
MAX_TPD   = args.max_trades_per_day if args.max_trades_per_day is not None else config.MAX_TRADES_PER_DAY
CUTOFF    = config.CUTOFF
RESULTS_DIR = config.RESULTS_DIR

TAG = args.tag or f"stage2_{TARGET.lower()}"

VAL_DAYS          = 14     # days at end of train window used to pick threshold
DEFAULT_THRESHOLD = 0.65   # fallback if val has too few labelled bars

# Auto-detect Stage 1 feather: prefer the full-universe h3 feather
if args.stage1_feather is not None:
    STAGE1_FEATHER = args.stage1_feather
else:
    candidates = [
        os.path.join(RESULTS_DIR, "lgbm_h3_full_correct_predictions.feather"),
        os.path.join(RESULTS_DIR, "lgbm_orderflow_h3_full_predictions.feather"),
        os.path.join(RESULTS_DIR, "lgbm_h3_winners_taker_predictions.feather"),
    ]
    STAGE1_FEATHER = next((p for p in candidates if os.path.exists(p)), None)
    if STAGE1_FEATHER is None:
        raise FileNotFoundError(
            "No Stage 1 feather found. Specify --stage1-feather path."
        )

os.makedirs(RESULTS_DIR, exist_ok=True)

LGB_PARAMS = dict(
    objective        = "binary",
    metric           = "auc",
    n_estimators     = config.LGBM_N_ESTIMATORS,
    learning_rate    = config.LGBM_LEARNING_RATE,
    num_leaves       = config.LGBM_NUM_LEAVES,
    min_child_samples= 50,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    reg_alpha        = 0.1,
    reg_lambda       = 0.1,
    n_jobs           = -1,
    verbose          = -1,
)

print(f"Target     : {TARGET}")
print(f"Stage 1    : {STAGE1_FEATHER}")
print(f"Parquet    : {PARQUET}")
print(f"Horizon    : {HORIZON} bars")
print(f"Fee/side   : {FEE_PCT:.4f}  ({FEE_PCT*100:.2f}%)")
print(f"Tag        : {TAG}\n")

# ── Load Stage 1 predictions → market consensus signal ────────────────────────

print(f"Loading Stage 1 predictions from {os.path.basename(STAGE1_FEATHER)}...")
s1 = pd.read_feather(STAGE1_FEATHER)
s1["timestamp"] = pd.to_datetime(s1["timestamp"])

# Exclude the target coin from Stage 1 consensus (no look-ahead on the target itself)
s1 = s1[s1["symbol"] != TARGET]

# Optionally restrict consensus to a subset of symbols
if args.stage1_symbols_file is not None:
    with open(args.stage1_symbols_file) as f:
        stage1_symbols = {l.strip() for l in f if l.strip()}
    s1 = s1[s1["symbol"].isin(stage1_symbols)]
    print(f"  Stage 1 filtered to {s1['symbol'].nunique()} symbols from {args.stage1_symbols_file}")

s1_valid = s1.dropna(subset=["proba"])

# Aggregate by timestamp: market-breadth metrics
consensus = s1_valid.groupby("timestamp")["proba"].agg(
    market_bull_frac  = lambda x: (x > 0.5).mean(),
    market_mean_proba = "mean",
    market_n_coins    = "count",
).reset_index()

# Forward-fill to a dense 1-min grid (at most 15 min stale)
ts_min = consensus["timestamp"].min().floor("min")
ts_max = consensus["timestamp"].max().ceil("min")
minute_grid = pd.date_range(ts_min, ts_max, freq="1min")

consensus = consensus.set_index("timestamp").reindex(minute_grid)
consensus["market_bull_frac"]  = consensus["market_bull_frac"].ffill(limit=15)
consensus["market_mean_proba"] = consensus["market_mean_proba"].ffill(limit=15)
consensus["market_n_coins"]    = consensus["market_n_coins"].ffill(limit=15).fillna(0)
consensus.index.name = "timestamp"
consensus = consensus.reset_index()

stage1_cols = ["market_bull_frac", "market_mean_proba", "market_n_coins"]

print(f"  Coins in consensus: {s1_valid['symbol'].nunique()} (excluding {TARGET})")
print(f"  Consensus timestamps: {len(consensus):,}")
print(f"  Date range: {consensus['timestamp'].min():%Y-%m-%d} → {consensus['timestamp'].max():%Y-%m-%d}")
coverage = consensus["market_bull_frac"].notna().mean()
print(f"  Coverage after ffill: {coverage:.1%}")
del s1, s1_valid

# ── Load target coin data ─────────────────────────────────────────────────────

print(f"\nLoading {TARGET} from parquet...")
import duckdb

needed_cols = list(dict.fromkeys(
    FEATURE_COLS_ALL + [LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL,
                        "timestamp", "symbol", "close", "high", "low", "spread_mean"]
))
col_sql = ", ".join(f'"{c}"' for c in needed_cols)

target_df = duckdb.query(f"""
    SELECT {col_sql}
    FROM read_parquet('{PARQUET}')
    WHERE symbol = '{TARGET}'
      AND timestamp >= '{CUTOFF}'
    ORDER BY timestamp
""").df()

if len(target_df) == 0:
    raise ValueError(f"{TARGET} not found in parquet (or no data after cutoff {CUTOFF}).")

target_df["timestamp"] = pd.to_datetime(target_df["timestamp"])
print(f"  Loaded {len(target_df):,} bars for {TARGET}")

# ── Merge Stage 1 features into target dataframe ──────────────────────────────

print("\nMerging Stage 1 consensus features...")
target_df = target_df.sort_values("timestamp")
target_df = pd.merge_asof(
    target_df, consensus.sort_values("timestamp"),
    on="timestamp", direction="backward",
    tolerance=pd.Timedelta("16min"),
)

# Fill missing with neutral values
target_df["market_bull_frac"]  = target_df["market_bull_frac"].fillna(0.5).astype(np.float32)
target_df["market_mean_proba"] = target_df["market_mean_proba"].fillna(0.5).astype(np.float32)
target_df["market_n_coins"]    = target_df["market_n_coins"].fillna(0.0).astype(np.float32)

coverage = target_df["market_bull_frac"].ne(0.5).mean()
print(f"  Stage 1 coverage: {coverage:.1%} of target bars matched")

AUGMENTED_FEATURES = FEATURE_COLS_ALL + stage1_cols
print(f"  Total features: {len(AUGMENTED_FEATURES)}  "
      f"(original {len(FEATURE_COLS_ALL)} + stage1 {len(stage1_cols)})")

# ── Walk-forward fold setup ───────────────────────────────────────────────────

t_min = target_df["timestamp"].min()
t_max = target_df["timestamp"].max()

splitter   = WalkForwardSplitter(train_days=config.LGBM_TRAIN_DAYS,
                                  test_days=config.LGBM_TEST_DAYS)
fold_dates = list(splitter.iter_dates(t_min, t_max))
n_folds    = len(fold_dates)
print(f"\nFolds: {n_folds}  ({t_min:%Y-%m-%d} → {t_max:%Y-%m-%d})\n")

# ── Output paths ─────────────────────────────────────────────────────────────

detail_path  = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_fold_results.csv")
summary_path = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_summary.csv")

# ── Walk-forward loop ─────────────────────────────────────────────────────────

detail_rows = []

for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(fold_dates):

    train_mask = (target_df["timestamp"] >= train_start) & (target_df["timestamp"] < train_end)
    test_mask  = (target_df["timestamp"] >= test_start)  & (target_df["timestamp"] < test_end)

    train_df = target_df[train_mask].copy()
    test_df  = target_df[test_mask].copy()

    train_labelled = train_df["label_dz"].notna()
    test_labelled  = test_df["label_dz"].notna()

    if train_labelled.sum() < 100:
        print(f"  Fold {fold_idx+1}: skipping — too few labelled training rows")
        continue

    X_train = np.nan_to_num(
        train_df.loc[train_labelled, AUGMENTED_FEATURES].values.astype(np.float32), nan=0.0
    )
    y_train = train_df.loc[train_labelled, "label_dz"].values.astype(int)

    X_test = np.nan_to_num(
        test_df.loc[test_labelled, AUGMENTED_FEATURES].values.astype(np.float32), nan=0.0
    )
    y_test = test_df.loc[test_labelled, "label_dz"].values.astype(int)

    pos_rate = y_train.mean()
    scale_pos_weight = (1 - pos_rate) / (pos_rate + 1e-9)

    model = lgb.LGBMClassifier(**LGB_PARAMS, scale_pos_weight=scale_pos_weight)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
    )

    if fold_idx == 0:
        imp = sorted(zip(AUGMENTED_FEATURES, model.feature_importances_), key=lambda x: -x[1])
        print("\n── Feature importances (fold 0) " + "─" * 30)
        for name, score in imp[:25]:
            print(f"  {name:<40s} {score:>6}")
        print()

    proba_test = model.predict_proba(
        pd.DataFrame(X_test, columns=AUGMENTED_FEATURES)
    )[:, 1]

    auc     = roc_auc_score(y_test, proba_test) if len(np.unique(y_test)) > 1 else 0.5
    prec_50 = precision_score(y_test, (proba_test >= 0.5).astype(int), zero_division=0)
    prec_75 = precision_score(y_test, (proba_test >= 0.75).astype(int), zero_division=0)

    # ── Pick threshold on val window (last VAL_DAYS of training period) ───────
    val_cutoff = train_end - pd.Timedelta(days=VAL_DAYS)
    val_mask   = (target_df["timestamp"] >= val_cutoff) & (target_df["timestamp"] < train_end)
    val_df     = target_df[val_mask].copy()
    val_labelled = val_df["label_dz"].notna()

    chosen_thresh = DEFAULT_THRESHOLD
    val_thresh_source = "default"

    if val_labelled.sum() >= 20:
        X_val_arr  = np.nan_to_num(
            val_df.loc[val_labelled, AUGMENTED_FEATURES].values.astype(np.float32), nan=0.0
        )
        val_proba  = model.predict_proba(
            pd.DataFrame(X_val_arr, columns=AUGMENTED_FEATURES)
        )[:, 1]
        val_df["proba"] = np.nan
        val_df.loc[val_labelled, "proba"] = val_proba

        val_sweep  = sweep_threshold(val_df, horizon=HORIZON,
                                     max_trades_per_day=MAX_TPD, fee_pct=FEE_PCT)
        best_val   = val_sweep.loc[val_sweep["mean_pnl_pct"].idxmax()]
        if best_val["n_trades"] > 0:
            chosen_thresh     = float(best_val["threshold"])
            val_thresh_source = "val"

    # ── Evaluate on test with the chosen threshold ────────────────────────────
    test_df = test_df.copy()
    test_df["proba"] = np.nan
    test_df.loc[test_labelled, "proba"] = proba_test

    _, test_summary = simulate(
        test_df, horizon=HORIZON,
        threshold=chosen_thresh,
        max_trades_per_day=MAX_TPD,
        fee_pct=FEE_PCT,
    )

    detail_rows.append({
        "fold_idx":        fold_idx,
        "train_start":     train_start.date(),
        "train_end":       train_end.date(),
        "test_start":      test_start.date(),
        "test_end":        test_end.date(),
        "pos_rate":        pos_rate,
        "auc":             auc,
        "prec_at_50":      prec_50,
        "prec_at_75":      prec_75,
        "threshold":       chosen_thresh,
        "thresh_source":   val_thresh_source,
        **test_summary,
    })

    print(
        f"  Fold {fold_idx+1}/{n_folds}: "
        f"train {train_start:%m/%d}→{train_end:%m/%d}  "
        f"test {test_start:%m/%d}→{test_end:%m/%d}  "
        f"AUC={auc:.4f}  prec@0.75={prec_75:.3f}  "
        f"thresh={chosen_thresh:.2f}({val_thresh_source})  "
        f"net={test_summary['total_return_pct']:+.2f}%  "
        f"mean_pnl={test_summary['mean_pnl_pct']:+.3f}%  "
        f"n_trades={int(test_summary['n_trades'])}"
    )

    # Incremental save
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(detail_path, index=False)
    detail_df.to_csv(summary_path, index=False)

# ── Final summary ─────────────────────────────────────────────────────────────

print("\n── Stage 2 sweep complete " + "─" * 40)
summary = pd.read_csv(summary_path)
print(summary[["fold_idx", "test_start", "test_end",
               "auc", "threshold", "thresh_source",
               "mean_pnl_pct", "total_return_pct",
               "sharpe", "win_rate", "n_trades"]].to_string(index=False))

active = summary[summary["n_trades"] > 0]
print(f"\nMedian mean_pnl_pct : {active['mean_pnl_pct'].median():+.3f}%")
print(f"Total net PnL       : {summary['total_return_pct'].sum():+.2f}%  (sum across folds)")
print(f"Folds > 0           : {(summary['total_return_pct'] > 0).sum()}/{len(summary)}")
print(f"Median Sharpe       : {active['sharpe'].median():.2f}")
print(f"Median AUC          : {summary['auc'].median():.4f}")
print(f"Val-picked thresh   : {(summary['thresh_source'] == 'val').sum()}/{len(summary)} folds")
print(f"\nResults → {detail_path}")
