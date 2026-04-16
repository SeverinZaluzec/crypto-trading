"""
Add cross-market aggregate features to an existing orderflow parquet.

For each timestamp, computes the mean of key features across all symbols
present at that bar, then adds:
  mkt_{feature}  — market-wide mean of that feature at this timestamp
  rel_{feature}  — this coin's value minus the market mean (relative position)

Also adds:
  pct_coins_positive_macd   — fraction of coins with MACD > 0
  pct_coins_above_ema20     — fraction of coins with close above EMA_20
  pct_coins_buy_imbalance   — fraction of coins with trade_imbalance > 0

Usage:
    python add_market_features.py
    python add_market_features.py --parquet data/orderflow_5m.parquet
"""

import argparse
import os
import numpy as np
import pandas as pd

import config


# Features to compute market mean + relative for
MKT_FEATURES = [
    "ATR_pct",
    "EMA_20_rel",
    "EMA_50_rel",
    "MACD_12_26_9_norm",
    "MACDh_12_26_9_norm",
    "trade_imbalance",
    "buy_vol_norm",
    "n_trades_norm",
]

# Boolean fraction features (pct of coins meeting condition)
PCT_FEATURES = {
    "pct_coins_positive_macd":    ("MACD_12_26_9_norm", lambda x: x > 0),
    "pct_coins_above_ema20":      ("EMA_20_rel",         lambda x: x > 0),
    "pct_coins_buy_imbalance":    ("trade_imbalance",    lambda x: x > 0),
}


def run(parquet: str, output: str):
    print(f"Loading {parquet}...")
    df = pd.read_parquet(parquet)
    print(f"Loaded {len(df):,} rows  ({df['symbol'].nunique()} symbols)")

    # ── Compute per-timestamp market aggregates ───────────────────────────────
    print("Computing cross-market aggregates...")

    present = [c for c in MKT_FEATURES if c in df.columns]
    missing = [c for c in MKT_FEATURES if c not in df.columns]
    if missing:
        print(f"  Skipping missing features: {missing}")

    # Mean of each feature across all symbols at each timestamp
    mkt_agg = df.groupby("timestamp")[present].mean()
    mkt_agg.columns = [f"mkt_{c}" for c in present]

    # Fraction features
    for new_col, (src_col, cond) in PCT_FEATURES.items():
        if src_col in df.columns:
            pct = df.groupby("timestamp")[src_col].apply(
                lambda x: cond(x).mean()
            ).rename(new_col)
            mkt_agg = mkt_agg.join(pct)

    print(f"  Market features computed: {list(mkt_agg.columns)}")

    # ── Merge back onto each row ──────────────────────────────────────────────
    df = df.merge(mkt_agg.reset_index(), on="timestamp", how="left")

    # ── Relative features (coin - market mean) ────────────────────────────────
    for col in present:
        mkt_col = f"mkt_{col}"
        if mkt_col in df.columns:
            df[f"rel_{col}"] = (df[col] - df[mkt_col]).astype(np.float32)

    # ── Cast new columns to float32 ───────────────────────────────────────────
    new_cols = [c for c in df.columns if c.startswith("mkt_") or c.startswith("rel_")
                or c.startswith("pct_coins_")]
    for col in new_cols:
        df[col] = df[col].astype(np.float32)

    print(f"Added {len(new_cols)} new features: {new_cols}")

    # ── Save ──────────────────────────────────────────────────────────────────
    print(f"Writing {output}...")
    df.to_parquet(output, index=False)
    print(f"Done → {output}")
    print(f"Total rows: {len(df):,}  columns: {len(df.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=config.PARQUET)
    parser.add_argument("--output",  default=None,
                        help="Output path. Default: input + '_market.parquet'")
    args = parser.parse_args()

    output = args.output or args.parquet.replace(".parquet", "_market.parquet")
    run(args.parquet, output)
