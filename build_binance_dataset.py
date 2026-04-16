"""
Build orderflow parquet from Binance US 1-minute klines.

Computes the same 16 features as build_orderflow_dataset.py so the output
is a drop-in replacement for orderflow_h3_full.parquet in lgbm_sweep.

Feature mapping from Binance klines:
  - TA features (ATR, EMA, MACD, BB)  — identical computation from OHLCV
  - spread_mean / spread_std          — set to 0 (not available; ~1% importance)
  - trade_imbalance                   — (taker_buy - taker_sell) / total_vol
  - buy_vol_norm / sell_vol_norm      — taker volumes normalised by 60-bar rolling mean
  - market_ratio                      — taker_buy_vol / total_vol (buy aggression fraction)
  - n_trades_norm                     — count normalised by 60-bar rolling mean
  - eth_ret_1h/4h/24h                 — from ETHUSDT klines (same computation)

Usage:
    python build_binance_dataset.py
    python build_binance_dataset.py --horizon 3 --output data/binance_h3.parquet
"""

import os
import gc
import argparse
import warnings
import numpy as np
import pandas as pd
import pandas_ta          # noqa — attaches .ta accessor
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR       = "/home/severin/BinanceUS1m"
OUTPUT_PARQUET = "/home/severin/algo_trading/data/binance_h3.parquet"
HORIZON        = 3
DZ_PCT         = 0.003
MIN_BARS       = 5000
EMA_WARMUP     = 60
BAR_SIZE       = 1      # minutes (1 = no resampling)
ETH_SYM        = "ETHUSDT"

SKIP_SYMS = {
    "USDCUSDT", "DAIUSDT", "BUSDUSDT", "TUSDUSDT", "USDPUSDT",
    "WBTCUSDT", "WETHUSDT", "PAXUSDT",
}

# Must match FEATURE_COLS_ALL in data_loader.py exactly
FEATURE_COLS = [
    "ATR_pct",
    "BBB_20_2.0_2.0",
    "EMA_20_rel",
    "EMA_50_rel",
    "MACD_12_26_9_norm",
    "MACDh_12_26_9_norm",
    "MACDs_12_26_9_norm",
    "spread_mean",       # set to 0 — not available from klines
    "spread_std",        # set to 0 — not available from klines
    "trade_imbalance",
    "buy_vol_norm",
    "sell_vol_norm",
    "market_ratio",
    "n_trades_norm",
    "eth_ret_1h",
    "eth_ret_4h",
    "eth_ret_24h",
]


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_symbol(sym: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, f"{sym}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    for col in ["open", "high", "low", "close", "volume", "taker_buy_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)
    return df


# ── Feature computation ────────────────────────────────────────────────────────

def add_orderflow_features(df: pd.DataFrame) -> pd.DataFrame:
    roll = 60
    buy_vol  = df["taker_buy_volume"].fillna(0.0)
    sell_vol = (df["volume"] - df["taker_buy_volume"]).clip(lower=0.0).fillna(0.0)
    total    = (buy_vol + sell_vol).replace(0, np.nan)
    rolling  = total.rolling(roll, min_periods=1).mean().replace(0, np.nan)

    df["trade_imbalance"] = (buy_vol - sell_vol) / (total + 1e-9)
    df["buy_vol_norm"]    = buy_vol  / rolling
    df["sell_vol_norm"]   = sell_vol / rolling
    df["market_ratio"]    = buy_vol  / (total + 1e-9)   # fraction of aggressive buying

    n = df["count"].astype(float).replace(0, np.nan)
    df["n_trades_norm"] = n / n.rolling(roll, min_periods=1).mean().replace(0, np.nan)

    # Spread not available — set to 0 so model ignores them (importance ~1%)
    df["spread_mean"] = 0.0
    df["spread_std"]  = 0.0
    return df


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

    bbb_col = [c for c in df.columns if c.startswith("BBB_")]
    if bbb_col and bbb_col[0] != "BBB_20_2.0_2.0":
        df = df.rename(columns={bbb_col[0]: "BBB_20_2.0_2.0"})
    elif not bbb_col:
        df["BBB_20_2.0_2.0"] = np.nan

    raw = [c for c in df.columns if c.startswith((
        "ATRr_", "BBL_", "BBM_", "BBU_", "BBP_",
    )) or c in ("EMA_20", "EMA_50", "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9")]
    df = df.drop(columns=raw, errors="ignore")
    return df


def add_labels(df: pd.DataFrame, horizon: int, dz_pct: float) -> pd.DataFrame:
    log_close = np.log(df["close"].to_numpy(dtype=np.float64))
    n   = len(log_close)
    fwd = np.full(n, np.nan)
    fwd[:n - horizon] = log_close[horizon:] - log_close[:n - horizon]

    df["label_fwd"] = fwd
    dz = fwd.copy()
    dz[np.abs(fwd) < dz_pct] = np.nan
    df["label_dz"] = np.where(dz > 0, 1.0, np.where(dz < 0, 0.0, np.nan))
    return df


def build_eth_regime() -> pd.DataFrame | None:
    eth = load_symbol(ETH_SYM)
    if eth is None:
        return None
    log_close = np.log(eth["close"].astype(np.float64))
    out = eth[["timestamp"]].copy()
    out["eth_ret_1h"]  = (log_close - log_close.shift(60)).astype(np.float32)
    out["eth_ret_4h"]  = (log_close - log_close.shift(240)).astype(np.float32)
    out["eth_ret_24h"] = (log_close - log_close.shift(1440)).astype(np.float32)
    return out.set_index("timestamp")


# ── Main ───────────────────────────────────────────────────────────────────────

def build(horizon: int, output: str, bar_size: int = BAR_SIZE):
    os.makedirs(os.path.dirname(output), exist_ok=True)

    symbols = sorted(
        f.replace(".csv", "")
        for f in os.listdir(DATA_DIR)
        if f.endswith(".csv") and not f.endswith(":Zone.Identifier")
    )
    symbols = [s for s in symbols if s not in SKIP_SYMS]
    print(f"Found {len(symbols)} candidate symbols")

    eth_regime = build_eth_regime()
    if eth_regime is not None:
        print(f"ETH regime: {len(eth_regime):,} bars loaded")
    else:
        print("ETH regime: ETHUSDT not found — eth features will be NaN")

    tmp    = output + ".tmp"
    schema = None
    writer = None
    kept = skipped = 0

    for sym in tqdm(symbols, desc="Building"):
        try:
            df = load_symbol(sym)
            if df is None or len(df) < MIN_BARS:
                skipped += 1
                continue

            if bar_size > 1:
                df = df.set_index("timestamp")
                df = df.resample(f"{bar_size}min").agg({
                    "open": "first", "high": "max", "low": "min",
                    "close": "last", "volume": "sum",
                    "count": "sum", "taker_buy_volume": "sum",
                }).dropna(subset=["close"]).reset_index()

            df = add_orderflow_features(df)
            df = add_ta_features(df)
            df = add_labels(df, horizon, DZ_PCT)
            df = df.iloc[EMA_WARMUP:].reset_index(drop=True)

            if eth_regime is not None and sym != ETH_SYM:
                df = df.merge(eth_regime.reset_index(), on="timestamp", how="left")
            else:
                df["eth_ret_1h"] = df["eth_ret_4h"] = df["eth_ret_24h"] = np.nan

            df["symbol"] = sym

            for col in FEATURE_COLS + ["label_fwd", "label_dz"]:
                if col in df.columns:
                    df[col] = df[col].astype(np.float32)

            table = pa.Table.from_pandas(df, preserve_index=False)
            if schema is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp, schema)
            else:
                table = table.cast(schema)

            writer.write_table(table)
            kept += 1

        except Exception as e:
            tqdm.write(f"  SKIP {sym}: {e}")
            skipped += 1
        finally:
            if "df" in dir():
                del df
            gc.collect()

    if writer:
        writer.close()

    if kept == 0:
        print("No symbols processed — check DATA_DIR and that download ran first")
        return

    os.replace(tmp, output)
    print(f"\nDone: {kept} symbols written, {skipped} skipped")
    print(f"Output: {output}")

    ts = pd.read_parquet(output, columns=["symbol", "label_dz"])
    print(f"Total rows : {len(ts):,}")
    print(f"Symbols    : {ts['symbol'].nunique()}")
    pos = (ts["label_dz"] == 1).sum()
    neg = (ts["label_dz"] == 0).sum()
    na  = ts["label_dz"].isna().sum()
    print(f"Label      : pos={pos:,} ({pos/len(ts):.1%})  "
          f"neg={neg:,} ({neg/len(ts):.1%})  dz={na:,} ({na/len(ts):.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon",  type=int, default=HORIZON)
    parser.add_argument("--output",            default=OUTPUT_PARQUET)
    parser.add_argument("--bar-size", type=int, default=BAR_SIZE)
    args = parser.parse_args()
    build(args.horizon, args.output, args.bar_size)
