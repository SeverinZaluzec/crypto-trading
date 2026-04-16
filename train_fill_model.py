"""
Train a fill classifier from real fill_rate_test.csv outcomes, then
apply it to the parquet to generate fill_proba as a new feature/filter.

Workflow:
  1. Load fill_rate_test.csv — real labeled fills (1) and cancels (0)
  2. Join to parquet on (symbol, bar timestamp) to get feature vectors
  3. Train LightGBM fill classifier
  4. Evaluate: AUC, fill rate by ATR bucket (vs simulator prediction)
  5. Score recent parquet rows and save fill_proba parquet for use in sweep

Usage:
    python train_fill_model.py
    python train_fill_model.py --min-samples 200   # wait until N resolved orders
    python train_fill_model.py --score-days 180    # score last N days of parquet
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS_ALL
import config

FILL_CSV    = "fill_rate_test.csv"
OUTPUT_PARQUET = "data/fill_proba.parquet"
MIN_SAMPLES = 100   # minimum resolved orders before training is meaningful


def load_labeled(fill_csv: str, parquet: str) -> pd.DataFrame | None:
    """
    Join fill outcomes to parquet features.
    Bar timestamp = bar_time rounded down to 1-min floor.
    """
    df = pd.read_csv(fill_csv)
    df = df[df["outcome"].isin(["filled", "cancelled"])].copy()
    df["label"] = (df["outcome"] == "filled").astype(int)

    # Parse bar_time → timestamp floored to minute
    df["timestamp"] = pd.to_datetime(
        df["bar_time"].str.replace(" UTC", "", regex=False),
        format="%Y-%m-%dT%H:%M"
    ).dt.floor("1min")

    print(f"Resolved orders: {len(df)}  "
          f"filled={df['label'].sum()}  cancelled={(df['label']==0).sum()}")
    print(f"Fill rate: {df['label'].mean():.1%}")

    if len(df) < MIN_SAMPLES:
        print(f"Only {len(df)} resolved orders — need at least {MIN_SAMPLES}. "
              f"Keep running fill_rate_test.py.")
        return None

    # Load matching parquet rows
    t_min = df["timestamp"].min() - pd.Timedelta(minutes=1)
    t_max = df["timestamp"].max() + pd.Timedelta(minutes=1)
    syms  = df["symbol"].unique().tolist()
    sym_filter = ", ".join(f"'{s}'" for s in syms)

    import duckdb
    needed = list(dict.fromkeys(FEATURE_COLS_ALL + ["timestamp", "symbol"]))
    col_sql = ", ".join(f'"{c}"' for c in needed)
    feats_df = duckdb.query(f"""
        SELECT {col_sql} FROM read_parquet('{parquet}')
        WHERE timestamp >= '{t_min}' AND timestamp <= '{t_max}'
          AND symbol IN ({sym_filter})
    """).df()
    feats_df["timestamp"] = pd.to_datetime(feats_df["timestamp"]).dt.floor("1min")

    # Join on (symbol, timestamp)
    merged = df.merge(feats_df, on=["symbol", "timestamp"], how="inner")
    print(f"Joined: {len(merged)}/{len(df)} orders matched to parquet features")

    if len(merged) < MIN_SAMPLES // 2:
        print("Too few matches — parquet may not cover the fill test time range yet.")
        return None

    return merged


def train_and_evaluate(labeled: pd.DataFrame) -> lgb.LGBMClassifier:
    X = np.nan_to_num(
        labeled[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0
    )
    y = labeled["label"].values.astype(int)

    pos_rate = y.mean()
    scale_pw = (1 - pos_rate) / (pos_rate + 1e-9)
    print(f"\nPos rate: {pos_rate:.3f}  scale_pos_weight: {scale_pw:.1f}")

    lgb_params = dict(
        objective="binary", metric="auc",
        n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=10,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        scale_pos_weight=scale_pw,
        n_jobs=-1, verbose=-1,
    )

    # Cross-validated AUC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for train_idx, val_idx in cv.split(X, y):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(X[train_idx], y[train_idx])
        p = m.predict_proba(X[val_idx])[:, 1]
        if len(np.unique(y[val_idx])) > 1:
            aucs.append(roc_auc_score(y[val_idx], p))
    print(f"CV AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  (5-fold)")

    # Full model
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(X, y)

    # Feature importances
    imp = sorted(zip(FEATURE_COLS_ALL, model.feature_importances_), key=lambda x: -x[1])
    print("\nTop feature importances:")
    for name, score in imp[:10]:
        print(f"  {name:<35s} {score:>6}")

    # Fill rate by ATR bucket
    labeled = labeled.copy()
    labeled["fill_proba"] = model.predict_proba(X)[:, 1]
    labeled["atr_bucket"] = pd.qcut(labeled["ATR_pct"], q=5, labels=False,
                                     duplicates="drop")
    print("\nFill rate by ATR_pct quintile (real vs model predicted):")
    g = labeled.groupby("atr_bucket").agg(
        n        =("label", "count"),
        real_fill=("label", "mean"),
        pred_fill=("fill_proba", "mean"),
    )
    print(g.to_string())

    return model


def score_parquet(model: lgb.LGBMClassifier, parquet: str,
                  score_days: int, symbols_file: str | None,
                  output: str):
    """Score recent parquet rows and save fill_proba."""
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=score_days)

    sym_filter = ""
    if symbols_file:
        with open(symbols_file) as f:
            syms = [l.strip() for l in f if l.strip()]
        sym_list   = ", ".join(f"'{s}'" for s in syms)
        sym_filter = f"AND symbol IN ({sym_list})"

    import duckdb
    needed = list(dict.fromkeys(FEATURE_COLS_ALL + ["timestamp", "symbol"]))
    col_sql = ", ".join(f'"{c}"' for c in needed)
    df = duckdb.query(f"""
        SELECT {col_sql} FROM read_parquet('{parquet}')
        WHERE timestamp >= '{cutoff}' {sym_filter}
    """).df()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    X = np.nan_to_num(df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    df["fill_proba"] = model.predict_proba(X)[:, 1].astype(np.float32)

    out_df = df[["symbol", "timestamp", "fill_proba"]]
    out_df.to_parquet(output, index=False)
    print(f"\nScored {len(out_df):,} bars → {output}")
    print(f"fill_proba: mean={df['fill_proba'].mean():.3f}  "
          f">0.5: {(df['fill_proba']>0.5).mean():.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fill-csv",     default=FILL_CSV)
    parser.add_argument("--min-samples",  type=int,   default=MIN_SAMPLES)
    parser.add_argument("--score-days",   type=int,   default=180)
    parser.add_argument("--symbols-file", default="data/profitable_symbols.txt")
    parser.add_argument("--output",       default=OUTPUT_PARQUET)
    parser.add_argument("--no-score",     action="store_true",
                        help="Skip scoring the full parquet (just train + eval)")
    args = parser.parse_args()

    MIN_SAMPLES = args.min_samples

    labeled = load_labeled(args.fill_csv, config.PARQUET)
    if labeled is None:
        sys.exit(0)

    model = train_and_evaluate(labeled)

    if not args.no_score:
        score_parquet(model, config.PARQUET, args.score_days,
                      args.symbols_file, args.output)
        print(f"\nNext step: add fill_proba as a filter in lgbm_sweep:")
        print(f"  merge fill_proba parquet into test_df and require fill_proba >= threshold")
