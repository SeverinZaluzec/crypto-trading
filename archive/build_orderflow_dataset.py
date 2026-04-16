"""
Build a rich 1-min dataset from Kraken1m CSV files.

Per-bar features computed from raw tick data:
  OHLCV       — open, high, low, close, volume (from OHLCV csv)
  Trade flow  — buy_vol, sell_vol, trade_imbalance, market_buy_vol,
                market_sell_vol, n_trades
  Spread      — spread_mean, spread_std  (as fraction of mid-price)
  TA          — ATR_pct, EMA_20_rel, EMA_50_rel, MACD/h/s_norm, BBB

Label: forward log-return over HORIZON bars (label_fwd), plus dead-zone
  variant (label_dz) that masks bars within DZ_PCT of zero.

Output: single parquet at OUTPUT_PARQUET, one row per (symbol, bar).

Usage:
    python build_orderflow_dataset.py
    python build_orderflow_dataset.py --horizon 30 --output data/orderflow.parquet
"""

import os
import gc
import argparse
import warnings
import numpy as np
import pandas as pd
import pandas_ta  # noqa — attaches .ta accessor
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR       = "/home/severin/Kraken1m"
OUTPUT_PARQUET = "/home/severin/algo_trading/data/orderflow.parquet"
HORIZON        = 30          # forward bars for label
DZ_PCT         = 0.004       # dead-zone half-width (~0.3%)
MIN_BARS       = 5000        # skip symbols with fewer bars after merge
EMA_WARMUP     = 60          # bars needed before TA is valid

# Stablecoins / fiat to skip
SKIP_SYMBOLS = {
    "USDCUSD", "USDTUSD", "DAIUSD", "USDSUSD", "USDGUSD", "USDQUSD",
    "PYUSDUSD", "TUSD", "TUSDUSD", "EURUSD", "GBPUSD", "AUDUSD",
    "EURTUSD", "EURQUSD", "PAXGUSD", "WBTCUSD", "TBTCUSD", "ETHWUSD",
    "WUSD", "ETHPYUSD",
}

# ── Feature columns exported (must match paper_trader / model consumers) ──────

ORDERFLOW_FEATURE_COLS = [
    "ATR_pct",
    "BBB_20_2.0_2.0",
    "EMA_20_rel",
    "EMA_50_rel",
    "MACD_12_26_9_norm",
    "MACDh_12_26_9_norm",
    "MACDs_12_26_9_norm",
    "spread_mean",
    "spread_std",
    "trade_imbalance",
    "buy_vol_norm",
    "sell_vol_norm",
    "market_ratio",
    "n_trades_norm",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_ohlcv(sym: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, f"{sym}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.rename(columns=str.lower)
    df = df[["timestamp", "open", "high", "low", "close", "volume", "vwap", "count"]]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    # Drop bars with zero volume and zero OHLC (gap bars)
    df = df[df["close"] > 0].reset_index(drop=True)
    return df


def aggregate_trades(sym: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, f"{sym}_trades.csv")
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path, usecols=["timestamp", "volume", "buysell", "marketlimit"])
    t["timestamp"] = pd.to_datetime(t["timestamp"], errors="coerce")
    t = t.dropna(subset=["timestamp"])
    t["bar"]      = t["timestamp"].dt.floor("1min")
    is_buy        = (t["buysell"] == "b")
    is_market     = (t["marketlimit"] == "m")

    t["buy_vol"]         = t["volume"] * is_buy
    t["sell_vol"]        = t["volume"] * ~is_buy
    t["market_buy_vol"]  = t["volume"] * (is_buy & is_market)
    t["market_sell_vol"] = t["volume"] * (~is_buy & is_market)

    agg = t.groupby("bar").agg(
        buy_vol         = ("buy_vol",         "sum"),
        sell_vol        = ("sell_vol",        "sum"),
        market_buy_vol  = ("market_buy_vol",  "sum"),
        market_sell_vol = ("market_sell_vol", "sum"),
        n_trades        = ("volume",          "count"),
    ).reset_index().rename(columns={"bar": "timestamp"})
    return agg


def aggregate_spread(sym: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, f"{sym}_spread.csv")
    if not os.path.exists(path):
        return None
    s = pd.read_csv(path, usecols=["timestamp", "bid", "ask"])
    s["timestamp"] = pd.to_datetime(s["timestamp"], errors="coerce")
    s = s.dropna(subset=["timestamp"])
    s["mid"]    = (s["bid"] + s["ask"]) / 2
    s["spread"] = (s["ask"] - s["bid"]) / s["mid"].replace(0, np.nan)
    s["bar"]    = s["timestamp"].dt.floor("1min")
    g = s.groupby("bar")["spread"]
    agg = pd.DataFrame({
        "spread_mean": g.mean(),
        "spread_std":  g.std().fillna(0),
    }).reset_index().rename(columns={"bar": "timestamp"})
    return agg


def add_ta_features(df: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df.ta.atr(length=14, append=True)
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        df.ta.macd(append=True)
        df.ta.bbands(length=20, append=True)

    close = df["close"]
    atr   = df.get("ATRr_14", pd.Series(np.nan, index=df.index))

    df["ATR_pct"]            = atr / close
    df["EMA_20_rel"]         = (df.get("EMA_20", close) - close) / close
    df["EMA_50_rel"]         = (df.get("EMA_50", close) - close) / close
    df["MACD_12_26_9_norm"]  = df.get("MACD_12_26_9",  0.0) / close
    df["MACDh_12_26_9_norm"] = df.get("MACDh_12_26_9", 0.0) / close
    df["MACDs_12_26_9_norm"] = df.get("MACDs_12_26_9", 0.0) / close

    # Rename BBB to canonical name (pandas_ta version may vary)
    bbb_col = [c for c in df.columns if c.startswith("BBB_")]
    if bbb_col and bbb_col[0] != "BBB_20_2.0_2.0":
        df = df.rename(columns={bbb_col[0]: "BBB_20_2.0_2.0"})
    elif not bbb_col:
        df["BBB_20_2.0_2.0"] = np.nan

    # Drop raw TA columns (keep only our derived features)
    raw_ta = [c for c in df.columns if c.startswith((
        "ATRr_", "BBL_", "BBM_", "BBU_", "BBP_", "DMP_", "DMN_",
    )) or c in ("EMA_20", "EMA_50", "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9")]
    df = df.drop(columns=raw_ta, errors="ignore")
    return df


def add_labels(df: pd.DataFrame, horizon: int, dz_pct: float) -> pd.DataFrame:
    log_close = np.log(df["close"].to_numpy(dtype=np.float64))
    n = len(log_close)
    fwd = np.full(n, np.nan)
    fwd[:n - horizon] = log_close[horizon:] - log_close[:n - horizon]

    df["label_fwd"] = fwd
    # Dead-zone: NaN if |fwd| < dz_pct
    label_dz = fwd.copy()
    label_dz[np.abs(fwd) < dz_pct] = np.nan
    df["label_dz"]  = np.where(label_dz > 0, 1.0, np.where(label_dz < 0, 0.0, np.nan))
    return df


def normalize_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize volume-based features by rolling mean to make cross-symbol comparable."""
    roll = 60  # 60-bar rolling mean
    total_vol = (df["buy_vol"] + df["sell_vol"]).replace(0, np.nan)
    rolling_vol = total_vol.rolling(roll, min_periods=1).mean().replace(0, np.nan)

    df["trade_imbalance"] = (
        (df["buy_vol"] - df["sell_vol"]) / (df["buy_vol"] + df["sell_vol"] + 1e-9)
    )
    df["buy_vol_norm"]   = df["buy_vol"]  / rolling_vol
    df["sell_vol_norm"]  = df["sell_vol"] / rolling_vol
    df["n_trades_norm"]  = df["n_trades"] / df["n_trades"].rolling(roll, min_periods=1).mean().replace(0, np.nan)

    total_market = df["market_buy_vol"] + df["market_sell_vol"]
    df["market_ratio"] = total_market / (total_vol + 1e-9)
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def build(horizon: int, output: str):
    os.makedirs(os.path.dirname(output), exist_ok=True)

    # Discover symbols
    symbols = sorted(
        f.replace(".csv", "")
        for f in os.listdir(DATA_DIR)
        if f.endswith(".csv") and "_" not in f
    )
    symbols = [s for s in symbols if s not in SKIP_SYMBOLS]
    print(f"Found {len(symbols)} candidate symbols")

    tmp = output + ".tmp"
    writer = None
    kept = skipped = 0

    for sym in tqdm(symbols, desc="Symbols"):
        ohlcv  = load_ohlcv(sym)
        trades = aggregate_trades(sym)
        spread = aggregate_spread(sym)

        if ohlcv is None or trades is None or spread is None:
            skipped += 1
            continue

        # Merge — only keep bars that exist in OHLCV
        df = ohlcv.merge(trades, on="timestamp", how="left")
        df = df.merge(spread,  on="timestamp", how="left")

        # Fill bars with no trade activity as zero volume, NaN spread
        for col in ["buy_vol", "sell_vol", "market_buy_vol", "market_sell_vol", "n_trades"]:
            df[col] = df[col].fillna(0.0)

        # Only keep bars within trade data coverage (spread/trades started later)
        trade_start = trades["timestamp"].min()
        df = df[df["timestamp"] >= trade_start].reset_index(drop=True)

        if len(df) < MIN_BARS:
            skipped += 1
            continue

        df = normalize_volume_features(df)
        df = add_ta_features(df)
        df = add_labels(df, horizon, DZ_PCT)

        # Drop TA warmup rows
        df = df.iloc[EMA_WARMUP:].reset_index(drop=True)

        df["symbol"] = sym

        # Downcast int columns
        for col in df.select_dtypes(include=["int64"]).columns:
            df[col] = df[col].astype("int32")

        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(tmp, table.schema)
        writer.write_table(table)
        kept += 1

        del df, ohlcv, trades, spread, table
        gc.collect()

    if writer:
        writer.close()

    if kept == 0:
        print("No symbols processed — check DATA_DIR")
        return

    os.replace(tmp, output)
    print(f"\nDone: {kept} symbols written, {skipped} skipped")
    print(f"Output: {output}")

    # Quick stats
    ts = pd.read_parquet(output, columns=["symbol", "label_dz"])
    print(f"Total rows: {len(ts):,}")
    print(f"Symbols: {ts['symbol'].nunique()}")
    pos = (ts["label_dz"] == 1).sum()
    neg = (ts["label_dz"] == 0).sum()
    na  = ts["label_dz"].isna().sum()
    print(f"Label: pos={pos:,} ({pos/len(ts):.1%})  neg={neg:,} ({neg/len(ts):.1%})  dz={na:,} ({na/len(ts):.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--output",  default=OUTPUT_PARQUET)
    args = parser.parse_args()
    build(args.horizon, args.output)
