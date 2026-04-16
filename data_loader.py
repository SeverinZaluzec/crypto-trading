"""
Data loader for Kraken OHLCV data.

Merges historic quarterly data (unix timestamps, no header) with logged 1-min data
(datetime strings, with header). Aggregates orderbook/spread/trade files into
per-minute features. Respects gap boundaries when computing indicators.
"""

import os
import numpy as np
import pandas as pd
import pandas_ta as ta

# ── Paths ──────────────────────────────────────────────────────────────────────

HISTORIC_DIR = "/home/severin/Kraken_OHLCVT/master_q4"
LOGGED_DIR   = "/home/severin/Kraken1m"

# ── Constants ──────────────────────────────────────────────────────────────────

# A gap larger than this (in minutes) will be treated as a segment boundary.
# Rolling features will not cross segment boundaries.
GAP_THRESHOLD_MINUTES = 10

# Zero-volume candles in logged data are forward-filled prices with no real trades.
# Flag these but keep them (useful for price continuity); just don't use as targets.
FLAG_ZERO_VOLUME = True


# ── Low-level loaders ──────────────────────────────────────────────────────────

def _load_historic(symbol: str) -> pd.DataFrame | None:
    """Load quarterly historic 1-min OHLCV. Returns None if file not found.
    Handles two formats:
      - No header (most coins): timestamp, open, high, low, close, volume, count
      - With header (e.g. BTCUSD): timestamp, open, high, low, close, volume, trades
    """
    path = os.path.join(HISTORIC_DIR, f"{symbol}_1.csv")
    if not os.path.exists(path):
        return None

    # Detect header by checking if the first field of the first row is numeric
    with open(path) as f:
        first = f.readline().split(",")[0].strip()
    has_header = not first.lstrip("-").replace(".", "").isdigit()

    df = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=None if has_header else ["timestamp", "open", "high", "low", "close", "volume", "count"],
    )

    # Normalise column names (BTCUSD uses "trades" instead of "count")
    df = df.rename(columns={"trades": "count"})
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="s", utc=True)
    df = df[df["timestamp"] >= pd.Timestamp("2009-01-01", tz="UTC")]
    return df


def _load_logged_ohlcv(symbol: str) -> pd.DataFrame | None:
    """Load self-logged 1-min OHLCV. Returns None if file not found."""
    path = os.path.join(LOGGED_DIR, f"{symbol}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    # Ensure timezone-aware
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    # Drop vwap — not present in historic, and close is sufficient
    df = df.drop(columns=["vwap"], errors="ignore")
    return df


def _load_orderbook(symbol: str, side: str) -> pd.DataFrame | None:
    """
    Load orderbook ask or bid snapshots.
    Returns per-minute aggregates: mean price, mean volume.
    """
    path = os.path.join(LOGGED_DIR, f"{symbol}_orderbook_{side}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df = df.rename(columns={f"{side}_timestamp": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")

    df["timestamp"] = df["timestamp"].dt.floor("min")
    agg = df.groupby("timestamp").agg(
        **{
            f"{side}_price_mean": (f"{side}_price", "mean"),
            f"{side}_volume_mean": (f"{side}_volume", "mean"),
        }
    )
    return agg


def _load_spread(symbol: str) -> pd.DataFrame | None:
    """
    Load spread snapshots.
    Returns per-minute aggregates: mean/max bid-ask spread, mean mid price.
    """
    path = os.path.join(LOGGED_DIR, f"{symbol}_spread.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")

    df["spread"] = df["ask"] - df["bid"]
    df["mid"]    = (df["ask"] + df["bid"]) / 2
    df["timestamp"] = df["timestamp"].dt.floor("min")
    agg = df.groupby("timestamp").agg(
        spread_mean=("spread", "mean"),
        spread_max=("spread", "max"),
        mid_mean=("mid", "mean"),
    )
    return agg


def _load_trades(symbol: str) -> pd.DataFrame | None:
    """
    Load individual trades.
    Returns per-minute aggregates:
      - buy_volume, sell_volume, buy_sell_ratio  (order flow imbalance)
      - trade_count
      - large_trade_count  (trades > 95th percentile volume)
    """
    path = os.path.join(LOGGED_DIR, f"{symbol}_trades.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")

    large_threshold = df["volume"].quantile(0.95)
    df["is_large"] = df["volume"] > large_threshold
    df["is_buy"]   = df["buysell"] == "b"
    df["timestamp"] = df["timestamp"].dt.floor("min")

    buy_vol  = df[df["is_buy"]].groupby("timestamp")["volume"].sum().rename("buy_volume")
    sell_vol = df[~df["is_buy"]].groupby("timestamp")["volume"].sum().rename("sell_volume")
    count    = df.groupby("timestamp")["volume"].count().rename("trade_count")
    large    = df.groupby("timestamp")["is_large"].sum().rename("large_trade_count")

    agg = pd.concat([buy_vol, sell_vol, count, large], axis=1).fillna(0)
    agg["buy_sell_ratio"] = agg["buy_volume"] / (
        agg["buy_volume"] + agg["sell_volume"] + 1e-9
    )
    return agg


# ── Gap-aware indicator computation ───────────────────────────────────────────

def _add_segment_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'segment' column. A new segment starts whenever the gap between
    consecutive timestamps exceeds GAP_THRESHOLD_MINUTES.
    """
    delta = df["timestamp"].diff().dt.total_seconds() / 60
    df["segment"] = (delta > GAP_THRESHOLD_MINUTES).cumsum().astype(int)
    return df


def _compute_indicators_per_segment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicators within each gap-defined segment.
    Indicators are NaN at segment boundaries (within the warmup window).
    """
    result_parts = []

    for _, seg in df.groupby("segment"):
        seg = seg.copy()

        # Raw log returns
        seg["log_return_1"]  = np.log(seg["close"] / seg["close"].shift(1))
        seg["log_return_5"]  = np.log(seg["close"] / seg["close"].shift(5))
        seg["log_return_15"] = np.log(seg["close"] / seg["close"].shift(15))
        seg["log_return_60"] = np.log(seg["close"] / seg["close"].shift(60))

        # Volume normalised (z-score within segment)
        vol_mean = seg["volume"].mean()
        vol_std  = seg["volume"].std() + 1e-9
        seg["volume_zscore"] = (seg["volume"] - vol_mean) / vol_std

        # Momentum / trend
        seg.ta.rsi(length=14, append=True)       # RSI_14
        seg.ta.ema(length=20, append=True)       # EMA_20
        seg.ta.ema(length=50, append=True)       # EMA_50
        seg.ta.macd(append=True)                 # MACD_12_26_9, MACDh, MACDs
        seg.ta.bbands(length=20, append=True)    # BBL, BBM, BBU, BBB, BBP

        # Volatility
        seg.ta.atr(length=14, append=True)       # ATRr_14 (price units)

        # Normalise price-based indicators relative to close (avoid price-scale dependence)
        for col in ["EMA_20", "EMA_50"]:
            if col in seg.columns:
                seg[f"{col}_rel"] = (seg[col] - seg["close"]) / seg["close"]

        result_parts.append(seg)

    return pd.concat(result_parts)


# ── Main entry point ───────────────────────────────────────────────────────────

def load_market(
    symbol: str,
    add_indicators: bool = True,
    add_microstructure: bool = True,
) -> pd.DataFrame:
    """
    Load and merge all data sources for a single market symbol.

    Parameters
    ----------
    symbol : str
        e.g. "ENAUSD", "BTCUSD"
    add_indicators : bool
        Whether to compute technical indicators (gap-aware).
    add_microstructure : bool
        Whether to merge orderbook / spread / trade features.

    Returns
    -------
    pd.DataFrame
        Index: integer. Columns include timestamp, OHLCV, features, flags.
        'no_trade'  : bool — zero-volume candle (forward-filled price, no real trade)
        'segment'   : int  — gap segment ID (indicators don't cross segment boundaries)
        'symbol'    : str  — market symbol (useful when stacking multiple markets)
    """
    # ── 1. Load and merge OHLCV ────────────────────────────────────────────────
    historic = _load_historic(symbol)
    logged   = _load_logged_ohlcv(symbol)

    parts = [df for df in [historic, logged] if df is not None]
    if not parts:
        raise FileNotFoundError(f"No data found for symbol: {symbol}")

    ohlcv = pd.concat(parts, ignore_index=True)
    ohlcv = ohlcv.sort_values("timestamp")
    ohlcv = ohlcv.drop_duplicates(subset="timestamp", keep="last")  # logged wins on overlap
    ohlcv = ohlcv.reset_index(drop=True)

    # ── 2. Flag zero-volume candles ────────────────────────────────────────────
    ohlcv["no_trade"] = (ohlcv["volume"] == 0) | (ohlcv["count"] == 0)

    # ── 3. Gap segmentation ────────────────────────────────────────────────────
    ohlcv = _add_segment_ids(ohlcv)

    # ── 4. Technical indicators (gap-aware) ────────────────────────────────────
    if add_indicators:
        ohlcv = _compute_indicators_per_segment(ohlcv)
        # ATR as a fraction of price — same units as log-returns, comparable across markets
        # BBP can blow up when Bollinger bandwidth collapses to ~0 (flat-price periods)
        if "BBP_20_2.0_2.0" in ohlcv.columns:
            ohlcv["BBP_20_2.0_2.0"] = ohlcv["BBP_20_2.0_2.0"].clip(-0.5, 1.5)

        if "ATRr_14" in ohlcv.columns:
            ohlcv["ATR_pct"] = ohlcv["ATRr_14"] / ohlcv["close"]
            # ATR z-score: how elevated is current volatility vs its 500-bar history
            # High z-score = elevated vol regime → larger expected moves → easier to clear fees
            def _atr_zscore(s: pd.Series) -> pd.Series:
                roll_mean = s.rolling(500, min_periods=50).mean()
                roll_std  = s.rolling(500, min_periods=50).std().fillna(1e-9) + 1e-9
                return (s - roll_mean) / roll_std
            ohlcv["ATR_zscore"] = (
                ohlcv.groupby("segment")["ATR_pct"].transform(_atr_zscore)
            )
            # Normalise returns and MACD by ATR so all markets speak the same scale
            for col in ["log_return_1", "log_return_5", "log_return_15", "log_return_60"]:
                if col in ohlcv.columns:
                    ohlcv[f"{col}_norm"] = ohlcv[col] / ohlcv["ATR_pct"]
            for col in ["MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9"]:
                if col in ohlcv.columns:
                    ohlcv[f"{col}_norm"] = ohlcv[col] / ohlcv["close"]

        # Time-of-day and day-of-week (cyclical encoding, dimensionless, no rebuild needed later)
        ohlcv["hour_sin"] = np.sin(2 * np.pi * ohlcv["timestamp"].dt.hour / 24)
        ohlcv["hour_cos"] = np.cos(2 * np.pi * ohlcv["timestamp"].dt.hour / 24)
        ohlcv["dow_sin"]  = np.sin(2 * np.pi * ohlcv["timestamp"].dt.dayofweek / 7)
        ohlcv["dow_cos"]  = np.cos(2 * np.pi * ohlcv["timestamp"].dt.dayofweek / 7)

    # ── 5. Microstructure features ─────────────────────────────────────────────
    if add_microstructure:
        for loader, name in [
            (_load_orderbook(symbol, "ask"), "ask"),
            (_load_orderbook(symbol, "bid"), "bid"),
            (_load_spread(symbol),           "spread"),
            (_load_trades(symbol),           "trades"),
        ]:
            if loader is not None:
                ohlcv = ohlcv.merge(
                    loader.reset_index(),
                    on="timestamp",
                    how="left",
                )

    # ── 6. Tag symbol ──────────────────────────────────────────────────────────
    ohlcv["symbol"] = symbol
    ohlcv = ohlcv.sort_values("timestamp").reset_index(drop=True)

    return ohlcv


# ── Canonical feature list ────────────────────────────────────────────────────
#
# Only include columns that are price-scale-free and cross-market comparable.
# Raw price columns (close, EMA_20, BBL, ATRr_14, MACD, volume) are computed
# internally but excluded here — use their normalised counterparts instead.
#
# Microstructure columns are optional: only present for the logged period.
# The model must tolerate NaN in these columns (use imputation or masking).

FEATURE_COLS_OHLCV = [
    "ATR_pct",
    "BBB_20_2.0_2.0",
    "EMA_20_rel",
    "EMA_50_rel",
    "MACD_12_26_9_norm",
    "MACDh_12_26_9_norm",
    "MACDs_12_26_9_norm",
    "range_pct",
    "range_ma20",
    "range_ratio",
    "close_position",
]

FEATURE_COLS_MICRO = [
    "spread_mean",
    "spread_std",
    "trade_imbalance",
    "buy_vol_norm",
    "sell_vol_norm",
    "market_ratio",
    "n_trades_norm",
]

FEATURE_COLS_CROSS = [
    "eth_ret_1h",
    "eth_ret_4h",
    "eth_ret_24h",
]

FEATURE_COLS_MARKET = [
    # Market-wide means
    "mkt_ATR_pct",
    "mkt_EMA_20_rel",
    "mkt_EMA_50_rel",
    "mkt_MACD_12_26_9_norm",
    "mkt_MACDh_12_26_9_norm",
    "mkt_trade_imbalance",
    "mkt_buy_vol_norm",
    "mkt_n_trades_norm",
    # Fraction of coins meeting condition
    "pct_coins_positive_macd",
    "pct_coins_above_ema20",
    "pct_coins_buy_imbalance",
    # Relative: coin vs market mean
    "rel_ATR_pct",
    "rel_EMA_20_rel",
    "rel_EMA_50_rel",
    "rel_MACD_12_26_9_norm",
    "rel_MACDh_12_26_9_norm",
    "rel_trade_imbalance",
    "rel_buy_vol_norm",
    "rel_n_trades_norm",
]

# Combined list for convenience — matches ORDERFLOW_FEATURE_COLS in build_orderflow_dataset.py
# FEATURE_COLS_MARKET only present in parquets built with add_market_features.py
FEATURE_COLS_ALL = FEATURE_COLS_OHLCV + FEATURE_COLS_MICRO + FEATURE_COLS_CROSS
FEATURE_COLS_ALL_MARKET = FEATURE_COLS_ALL + FEATURE_COLS_MARKET


# ── Convenience: list available markets ───────────────────────────────────────

def available_markets() -> list[str]:
    """Return symbols that have at least a logged OHLCV file."""
    files = os.listdir(LOGGED_DIR)
    return sorted(
        f.replace(".csv", "")
        for f in files
        if f.endswith(".csv")
        and not any(tag in f for tag in ["orderbook", "spread", "trades"])
        and not f.endswith(".Zone.Identifier")
    )
