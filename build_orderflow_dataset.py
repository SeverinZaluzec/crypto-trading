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
HISTORIC_DIR   = "/home/severin/Kraken_OHLCVT/master_q4"
OUTPUT_PARQUET = "/home/severin/algo_trading/data/orderflow.parquet"
HORIZON        = 30          # forward bars for label
DZ_PCT         = 0.003       # dead-zone half-width (~0.3%)
MIN_BARS       = 5000        # skip symbols with fewer bars after merge
EMA_WARMUP     = 60          # bars needed before TA is valid
MAX_SPREAD     = 1       # max median fractional spread — filters illiquid coins
BAR_SIZE       = 1           # bar size in minutes (1 = no resampling)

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
    # Intra-bar range features (fill probability proxies)
    "range_pct",        # (high - low) / close
    "range_ma20",       # 20-bar rolling mean of range_pct
    "range_ratio",      # range_pct / range_ma20 — unusually tight or wide
    "close_position",   # (close - low) / (high - low) — 0=closed at low, 1=at high
    "spread_mean",
    "spread_std",
    "trade_imbalance",
    "buy_vol_norm",
    "sell_vol_norm",
    "market_ratio",
    "n_trades_norm",
    # ETH regime features (cross-symbol context)
    "eth_ret_1h",
    "eth_ret_4h",
    "eth_ret_24h",
]

ETH_REGIME_SYM = "ETHUSD"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_ohlcv_historic(sym: str, start_ts: pd.Timestamp | None = None) -> pd.DataFrame | None:
    """Load quarterly historic 1-min OHLCV from Kraken_OHLCVT."""
    path = os.path.join(HISTORIC_DIR, f"{sym}_1.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        first = f.readline().split(",")[0].strip()
    has_header = not first.lstrip("-").replace(".", "").isdigit()
    df = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=None if has_header else ["timestamp", "open", "high", "low", "close", "volume", "count"],
    )
    df = df.rename(columns={"trades": "count"})
    # Filter by start date in unix-timestamp space before any parsing (saves RAM)
    if start_ts is not None:
        start_unix = int(start_ts.timestamp())
        df = df[pd.to_numeric(df.iloc[:, 0], errors="coerce") >= start_unix]
    if df.empty:
        return None
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="s", utc=True)
    df["vwap"] = np.nan  # not present in historic
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(np.int32)
    return df[["timestamp", "open", "high", "low", "close", "volume", "vwap", "count"]]


def load_ohlcv(sym: str) -> pd.DataFrame | None:
    # Logged data (Sept 2025+)
    logged_path = os.path.join(DATA_DIR, f"{sym}.csv")
    logged = None
    if os.path.exists(logged_path):
        logged = pd.read_csv(logged_path)
        logged = logged.rename(columns=str.lower)
        logged["timestamp"] = pd.to_datetime(logged["timestamp"], utc=True, errors="coerce").dt.tz_convert(None)
        logged = logged[["timestamp", "open", "high", "low", "close", "volume", "vwap", "count"]]
        for col in ["open", "high", "low", "close", "volume", "vwap"]:
            logged[col] = pd.to_numeric(logged[col], errors="coerce").astype(np.float64)
        logged["count"] = pd.to_numeric(logged["count"], errors="coerce").fillna(0).astype(np.int32)

    # Historic data (up to end of 2025)
    historic = _load_ohlcv_historic(sym, start_ts=_HISTORIC_START) if _USE_HISTORIC else None
    # Convert historic timestamps to naive UTC to match logged (which is naive)
    if historic is not None:
        historic["timestamp"] = historic["timestamp"].dt.tz_convert(None)

    parts = [df for df in [historic, logged] if df is not None]
    if not parts:
        return None

    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp", keep="last")  # logged wins on overlap
    df = df.reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)
    return df


def aggregate_trades(sym: str) -> pd.DataFrame | None:
    path = os.path.join(DATA_DIR, f"{sym}_trades.csv")
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path, usecols=["timestamp", "volume", "buysell", "marketlimit"])
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True, errors="coerce").dt.tz_convert(None)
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
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True, errors="coerce").dt.tz_convert(None)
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

    # Intra-bar range features
    hl_range = (df["high"] - df["low"]).clip(lower=0)
    df["range_pct"]      = hl_range / close.replace(0, np.nan)
    df["range_ma20"]     = df["range_pct"].rolling(20, min_periods=1).mean()
    df["range_ratio"]    = df["range_pct"] / df["range_ma20"].replace(0, np.nan)
    df["close_position"] = (close - df["low"]) / (hl_range + 1e-12)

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
    label_dz = fwd.copy()
    label_dz[np.abs(fwd) < dz_pct] = np.nan
    df["label_dz"]  = np.where(label_dz > 0, 1.0, np.where(label_dz < 0, 0.0, np.nan))

    # ── Dip-then-rip label ────────────────────────────────────────────────────
    # Positive when: price dips DIP_PCT within FILL_BARS then the trade is
    # profitable after round-trip maker fees.
    # Designed for limit_entry simulation: limit placed at close*(1-DIP_PCT),
    # fill expected within FILL_BARS, exit at bar i+horizon.
    DIP_PCT   = 0.002                        # limit offset below close
    FILL_BARS = max(1, horizon // 3)         # bars to look for fill
    FEE_PCT   = 0.0025                       # 0.25% maker per side
    fee_rt    = 2.0 * np.log(1.0 + FEE_PCT)
    limit_log = np.log(1.0 - DIP_PCT)       # log(limit/close), negative

    if "low" in df.columns:
        log_low = np.log(df["low"].to_numpy(dtype=np.float64))

        # Forward min log-low relative to close, over next FILL_BARS bars
        min_rel_low = np.full(n, np.inf)
        for k in range(1, FILL_BARS + 1):
            if k < n:
                min_rel_low[:n - k] = np.minimum(
                    min_rel_low[:n - k],
                    log_low[k:] - log_close[:n - k],
                )
        min_rel_low[n - FILL_BARS:] = np.nan

        dips            = min_rel_low <= limit_log          # limit gets touched
        ret_from_entry  = fwd - limit_log                   # return from limit price
        profitable      = ret_from_entry >= fee_rt          # clears round-trip fee

        label_dr = np.where(
            np.isnan(min_rel_low) | np.isnan(fwd),
            np.nan,
            np.where(dips & profitable, 1.0, 0.0),
        )
        df["label_dip_rip"] = label_dr.astype(np.float32)

        # ── Fill label ────────────────────────────────────────────────────────
        # Positive when: price dips to limit within FILL_BARS (regardless of
        # final return). Used by the two-model sweep as an independent signal
        # for fill probability.
        fill_label = np.where(
            np.isnan(min_rel_low),
            np.nan,
            np.where(dips, 1.0, 0.0),
        )
        df["fill_label"] = fill_label.astype(np.float32)
    else:
        df["label_dip_rip"] = np.nan
        df["fill_label"]    = np.nan

    return df


def normalize_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize volume-based features by rolling mean to make cross-symbol comparable."""
    roll = 60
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


def resample_bars(df: pd.DataFrame, bar_size: int) -> pd.DataFrame:
    """Resample 1-minute bars to N-minute bars."""
    df = df.set_index("timestamp")
    rule = f"{bar_size}min"
    ohlcv = df[["open", "high", "low", "close", "volume", "vwap", "count"]].resample(rule).agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
        "vwap":   "mean",
        "count":  "sum",
    })
    trades = df[["buy_vol", "sell_vol", "market_buy_vol", "market_sell_vol", "n_trades"]].resample(rule).sum()
    spread = df[["spread_mean", "spread_std"]].resample(rule).mean()

    out = pd.concat([ohlcv, trades, spread], axis=1).dropna(subset=["close"]).reset_index()
    return out


def build_eth_regime() -> pd.DataFrame | None:
    """
    Load ETHUSD OHLCV and compute rolling log-returns as market regime features.
    Returns a DataFrame indexed by timestamp with eth_ret_1h / 4h / 24h columns,
    or None if ETHUSD is not available.
    """
    eth = load_ohlcv(ETH_REGIME_SYM)
    if eth is None:
        return None
    log_close = np.log(eth["close"].astype(np.float64))
    eth = eth[["timestamp"]].copy()
    eth["eth_ret_1h"]  = (log_close - log_close.shift(60)).astype(np.float32)
    eth["eth_ret_4h"]  = (log_close - log_close.shift(240)).astype(np.float32)
    eth["eth_ret_24h"] = (log_close - log_close.shift(1440)).astype(np.float32)
    return eth.set_index("timestamp")


# ── Main ──────────────────────────────────────────────────────────────────────

_HISTORIC_START: pd.Timestamp | None = None  # set by build()
_USE_HISTORIC: bool = True                    # set by build()

def build(horizon: int, output: str, max_spread: float | None = MAX_SPREAD, bar_size: int = BAR_SIZE, start_date: str | None = None, no_historic: bool = False):
    global _HISTORIC_START, _USE_HISTORIC
    _USE_HISTORIC   = not no_historic
    _HISTORIC_START = pd.Timestamp(start_date) if (start_date and not no_historic) else None

    os.makedirs(os.path.dirname(output), exist_ok=True)

    symbols = sorted(
        f.replace(".csv", "")
        for f in os.listdir(DATA_DIR)
        if f.endswith(".csv") and "_" not in f
    )
    symbols = [s for s in symbols if s not in SKIP_SYMBOLS]
    print(f"Found {len(symbols)} candidate symbols")
    print(f"Bar size          : {bar_size}min")
    print(f"Spread filter     : {'<= ' + str(max_spread) if max_spread else 'disabled'}")

    eth_regime = build_eth_regime()
    if eth_regime is not None:
        print(f"ETH regime: {len(eth_regime):,} bars loaded")
    else:
        print("ETH regime: ETHUSD not found, skipping regime features")

    tmp = output + ".tmp"
    schema = None
    writer = None
    kept = skipped = 0

    for sym in tqdm(symbols, desc="Symbols"):
        try:
            ohlcv  = None
            ohlcv  = load_ohlcv(sym)
            if ohlcv is not None and start_date is not None:
                ohlcv = ohlcv[ohlcv["timestamp"] >= pd.Timestamp(start_date)].reset_index(drop=True)
            trades = aggregate_trades(sym)
            spread = aggregate_spread(sym)

            if ohlcv is None:
                skipped += 1
                continue

            # Liquidity filter — only apply when we have spread data (logged period)
            if max_spread is not None and spread is not None:
                median_spread = spread["spread_mean"].median()
                if median_spread > max_spread:
                    tqdm.write(f"  SKIP {sym}: spread {median_spread:.5f} > {max_spread}")
                    skipped += 1
                    continue

            df = ohlcv.copy()
            if trades is not None:
                df = df.merge(trades, on="timestamp", how="left")
            if spread is not None:
                df = df.merge(spread, on="timestamp", how="left")

            for col in ["buy_vol", "sell_vol", "market_buy_vol", "market_sell_vol", "n_trades"]:
                df[col] = df[col].fillna(0.0) if col in df.columns else 0.0

            if bar_size > 1:
                df = resample_bars(df, bar_size)

            if len(df) < MIN_BARS:
                skipped += 1
                continue

            df = normalize_volume_features(df)
            df = add_ta_features(df)
            df = add_labels(df, horizon, DZ_PCT)
            df = df.iloc[EMA_WARMUP:].reset_index(drop=True)

            # Merge ETH regime features (left join on timestamp)
            if eth_regime is not None and sym != ETH_REGIME_SYM:
                df = df.merge(eth_regime.reset_index(), on="timestamp", how="left")
            else:
                df["eth_ret_1h"]  = np.nan
                df["eth_ret_4h"]  = np.nan
                df["eth_ret_24h"] = np.nan

            df["symbol"] = sym

            # Ensure consistent float dtype for all feature/label columns
            for col in ORDERFLOW_FEATURE_COLS + ["label_fwd", "label_dz", "fill_label"]:
                if col in df.columns:
                    df[col] = df[col].astype(np.float32)

            table = pa.Table.from_pandas(df, preserve_index=False)

            # Cast to schema of first symbol to avoid mismatches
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
            continue

        finally:
            ohlcv = trades = spread = df = table = None
            gc.collect()

    if writer:
        writer.close()

    if kept == 0:
        print("No symbols processed — check DATA_DIR")
        return

    os.replace(tmp, output)
    print(f"\nDone: {kept} symbols written, {skipped} skipped")
    print(f"Output: {output}")

    ts = pd.read_parquet(output, columns=["symbol", "label_dz"])
    print(f"Total rows: {len(ts):,}")
    print(f"Symbols: {ts['symbol'].nunique()}")
    pos = (ts["label_dz"] == 1).sum()
    neg = (ts["label_dz"] == 0).sum()
    na  = ts["label_dz"].isna().sum()
    print(f"Label: pos={pos:,} ({pos/len(ts):.1%})  neg={neg:,} ({neg/len(ts):.1%})  dz={na:,} ({na/len(ts):.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon",    type=int,   default=HORIZON)
    parser.add_argument("--output",                 default=OUTPUT_PARQUET)
    parser.add_argument("--max-spread", type=float, default=MAX_SPREAD,
                        help="Max median fractional spread (default: 0.001). Pass 0 to disable.")
    parser.add_argument("--bar-size",   type=int,   default=BAR_SIZE,
                        help="Bar size in minutes (default: 1). e.g. 5 for 5-minute bars.")
    parser.add_argument("--start-date",   type=str,  default=None,
                        help="Earliest date to include from historic data (e.g. 2022-01-01). Default: all history.")
    parser.add_argument("--no-historic",  action="store_true",
                        help="Skip historic data entirely, use only logged Kraken1m data.")
    args = parser.parse_args()
    build(args.horizon, args.output,
          max_spread=args.max_spread if args.max_spread > 0 else None,
          bar_size=args.bar_size,
          start_date=args.start_date,
          no_historic=args.no_historic)
