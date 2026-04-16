"""
Paper trader — 3-bar LightGBM strategy on 1-minute Kraken bars.

Runs the lgbm_sweep strategy live:
  - Trains a single LightGBM binary classifier (label_dz) on recent parquet data.
  - Runs on 1-min bar timing, scores all liquid symbols, enters when proba >= threshold.
  - Exits exactly HORIZON (3) bars after entry — no stop-loss, no TP.
  - Fill price = ticker ask at entry, bid at exit (falls back to close if unavailable).

Feature note
------------
Microstructure features (trade_imbalance, buy/sell vol, market_ratio, n_trades_norm)
are computed from the Kraken public /Trades endpoint (last ~1000 trades per symbol).
spread_mean is fetched from the /Spread endpoint each bar.
ETH regime features (eth_ret_1h/4h/24h) are computed from a rolling ETH OHLC cache;
eth_ret_24h is unavailable until the cache reaches 1440 bars (~12 hours of running).

Usage
-----
    python paper_trader_3bar.py
    python paper_trader_3bar.py --threshold 0.75 --top-n 60
    python paper_trader_3bar.py --dry-run            # score-only, still logs with dry_run=True
"""

import os, sys, json, time, warnings, argparse
warnings.filterwarnings("ignore", message="X does not have valid feature names")
from datetime import datetime, timezone, timedelta
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta  # noqa — attaches .ta accessor
import lightgbm as lgb
import requests

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS_ALL
import config

# ── Constants ──────────────────────────────────────────────────────────────────

HORIZON         = config.HORIZON          # must match parquet (currently 3)
ENTRY_THRESHOLD = 0.75                    # default; override with --threshold
FEE_PCT         = config.LGBM_FEE_PCT    # per side (0.004 = Kraken taker base)

TRAIN_DAYS      = config.LGBM_TRAIN_DAYS  # days of parquet history for training
RETRAIN_DAYS    = 14                      # retrain every N calendar days

OHLC_BARS       = 200    # bars to fetch per symbol (EMA_50 warmup needs 50+)
ETH_CACHE_MAX   = 1441   # rolling bar cache for 24h ETH lookback (1440 + 1)
MAX_SPREAD_LIVE = 0.005  # only trade symbols with median spread <= this
MAX_SYMBOLS_DEF = 60     # default symbol cap (60 × 2 calls × 0.34s ≈ 41s/bar)
MAX_POSITIONS   = 3      # max concurrent open positions (prevents correlated cluster entries)

STATE_FILE  = Path(__file__).parent / "paper_trader_3bar_state.json"
TRADES_FILE = Path(__file__).parent / "paper_trader_3bar_trades.csv"

KRAKEN_BASE     = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 10
API_DELAY       = 0.34   # seconds between consecutive API calls


# ── Kraken REST helpers ────────────────────────────────────────────────────────

def fetch_ohlc(symbol: str, interval: int = 1,
               count: int = OHLC_BARS) -> pd.DataFrame | None:
    """Return the last `count` 1-min bars. The last bar is still forming."""
    try:
        resp = requests.get(f"{KRAKEN_BASE}/OHLC",
                            params={"pair": symbol, "interval": interval},
                            timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("error"):
            return None
        key = list(data["result"].keys())[0]
        df = pd.DataFrame(data["result"][key], columns=[
            "timestamp", "open", "high", "low", "close", "vwap", "volume", "count"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
        for col in ["open", "high", "low", "close", "volume", "vwap"]:
            df[col] = df[col].astype(float)
        df["count"] = df["count"].astype(int)
        return df.tail(count).reset_index(drop=True)
    except Exception:
        return None


def fetch_ticker_bid_ask(symbol: str) -> tuple[float, float] | None:
    """Return (bid, ask). Returns None on failure."""
    try:
        resp = requests.get(f"{KRAKEN_BASE}/Ticker",
                            params={"pair": symbol},
                            timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("error"):
            return None
        key = list(data["result"].keys())[0]
        return (float(data["result"][key]["b"][0]),
                float(data["result"][key]["a"][0]))
    except Exception:
        return None


def fetch_spread_mean(symbol: str) -> float | None:
    """Return most recent fractional spread (ask-bid)/mid from /Spread endpoint."""
    try:
        resp = requests.get(f"{KRAKEN_BASE}/Spread",
                            params={"pair": symbol},
                            timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("error"):
            return None
        key = list(data["result"].keys())[0]
        rows = data["result"][key]
        if not rows:
            return None
        _, bid, ask = rows[-1]
        bid, ask = float(bid), float(ask)
        mid = (bid + ask) / 2
        return (ask - bid) / mid if mid > 0 else None
    except Exception:
        return None


def fetch_micro_features(symbol: str) -> dict:
    """
    Fetch recent trades from Kraken public API and compute per-minute
    microstructure features for the most recent complete bar.

    Returns a dict with trade_imbalance, buy_vol_norm, sell_vol_norm,
    market_ratio, n_trades_norm, spread_std. Falls back to 0 on any error.
    """
    zeros = {
        "spread_std": 0.0, "trade_imbalance": 0.0,
        "buy_vol_norm": 0.0, "sell_vol_norm": 0.0,
        "market_ratio": 0.0, "n_trades_norm": 0.0,
    }
    try:
        resp = requests.get(f"{KRAKEN_BASE}/Trades",
                            params={"pair": symbol},
                            timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("error"):
            return zeros
        key = [k for k in data["result"] if k != "last"][0]
        rows = data["result"][key]
        if not rows:
            return zeros

        t = pd.DataFrame(rows, columns=["price", "volume", "timestamp", "buysell", "marketlimit", "misc", "trade_id"])
        t["timestamp"] = pd.to_datetime(t["timestamp"].astype(float), unit="s", utc=True)
        t["volume"]    = t["volume"].astype(float)
        t["bar"]       = t["timestamp"].dt.floor("1min")
        is_buy    = t["buysell"] == "b"
        is_market = t["marketlimit"] == "m"

        agg = t.groupby("bar").agg(
            buy_vol         = ("volume", lambda x: x[is_buy.loc[x.index]].sum()),
            sell_vol        = ("volume", lambda x: x[~is_buy.loc[x.index]].sum()),
            market_buy_vol  = ("volume", lambda x: x[(is_buy & is_market).loc[x.index]].sum()),
            market_sell_vol = ("volume", lambda x: x[(~is_buy & is_market).loc[x.index]].sum()),
            n_trades        = ("volume", "count"),
        ).reset_index()

        if len(agg) < 2:
            return zeros

        # Drop the last bar (still forming at query time)
        agg = agg.iloc[:-1]

        total_vol    = agg["buy_vol"] + agg["sell_vol"]
        roll_vol     = total_vol.rolling(60, min_periods=1).mean().replace(0, np.nan)
        roll_n       = agg["n_trades"].rolling(60, min_periods=1).mean().replace(0, np.nan)
        total_market = agg["market_buy_vol"] + agg["market_sell_vol"]

        agg["trade_imbalance"] = (agg["buy_vol"] - agg["sell_vol"]) / (total_vol + 1e-9)
        agg["buy_vol_norm"]    = agg["buy_vol"]  / roll_vol
        agg["sell_vol_norm"]   = agg["sell_vol"] / roll_vol
        agg["n_trades_norm"]   = agg["n_trades"] / roll_n
        agg["market_ratio"]    = total_market / (total_vol + 1e-9)

        r = agg.iloc[-1]
        return {
            "spread_std":      0.0,   # not derivable from trades alone
            "trade_imbalance": float(r["trade_imbalance"]) if not pd.isna(r["trade_imbalance"]) else 0.0,
            "buy_vol_norm":    float(r["buy_vol_norm"])    if not pd.isna(r["buy_vol_norm"])    else 0.0,
            "sell_vol_norm":   float(r["sell_vol_norm"])   if not pd.isna(r["sell_vol_norm"])   else 0.0,
            "market_ratio":    float(r["market_ratio"])    if not pd.isna(r["market_ratio"])    else 0.0,
            "n_trades_norm":   float(r["n_trades_norm"])   if not pd.isna(r["n_trades_norm"])   else 0.0,
        }
    except Exception:
        return zeros


# ── Feature computation ────────────────────────────────────────────────────────

def compute_features(
    ohlc:      pd.DataFrame,
    spread:    float | None,
    eth_cache: deque,
    micro:     dict | None = None,
) -> tuple[pd.Series | None, float | None]:
    """
    Compute FEATURE_COLS_ALL for the most recent closed bar (ohlc[-2]).
    Returns (feature_series, close_price) or (None, None) if warmup insufficient.

    Micro features requiring trade-flow data (trade_imbalance, buy/sell vol, etc.)
    are not available from the public OHLC endpoint and are set to 0.
    """
    if len(ohlc) < 70:
        return None, None

    df = ohlc.iloc[:-1].copy()   # drop the still-forming last bar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df.ta.atr(length=14, append=True)
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        df.ta.macd(append=True)
        df.ta.bbands(length=20, append=True)

    row   = df.iloc[-1]
    close = float(row["close"])

    atr = row.get("ATRr_14", np.nan)
    if pd.isna(atr) or atr == 0:
        return None, None

    def _get(col, default=np.nan):
        v = row.get(col, default)
        return float(v) if not pd.isna(v) else default

    bbb_col = next((c for c in df.columns if c.startswith("BBB_")), None)
    bbb_val = (float(df.iloc[-1][bbb_col])
               if bbb_col and not pd.isna(df.iloc[-1][bbb_col]) else np.nan)

    # ETH regime features from rolling cache
    eth_ret_1h = eth_ret_4h = eth_ret_24h = 0.0
    n_eth = len(eth_cache)
    if n_eth > 1:
        eth_log = np.log(np.array([r["close"] for r in eth_cache], dtype=np.float64))
        if n_eth > 60:
            eth_ret_1h  = float(eth_log[-1] - eth_log[-61])
        if n_eth > 240:
            eth_ret_4h  = float(eth_log[-1] - eth_log[-241])
        if n_eth > 1440:
            eth_ret_24h = float(eth_log[-1] - eth_log[-1441])

    feats = {
        # OHLCV-derived TA features
        "ATR_pct":            float(atr) / close,
        "BBB_20_2.0_2.0":     bbb_val,
        "EMA_20_rel":         (_get("EMA_20", close) - close) / close,
        "EMA_50_rel":         (_get("EMA_50", close) - close) / close,
        "MACD_12_26_9_norm":  _get("MACD_12_26_9",  0.0) / close,
        "MACDh_12_26_9_norm": _get("MACDh_12_26_9", 0.0) / close,
        "MACDs_12_26_9_norm": _get("MACDs_12_26_9", 0.0) / close,
        # Microstructure
        "spread_mean":     spread if spread is not None else np.nan,
        "spread_std":      micro.get("spread_std",      0.0) if micro else 0.0,
        "trade_imbalance": micro.get("trade_imbalance", 0.0) if micro else 0.0,
        "buy_vol_norm":    micro.get("buy_vol_norm",    0.0) if micro else 0.0,
        "sell_vol_norm":   micro.get("sell_vol_norm",   0.0) if micro else 0.0,
        "market_ratio":    micro.get("market_ratio",    0.0) if micro else 0.0,
        "n_trades_norm":   micro.get("n_trades_norm",   0.0) if micro else 0.0,
        # Cross-market ETH regime
        "eth_ret_1h":  eth_ret_1h,
        "eth_ret_4h":  eth_ret_4h,
        "eth_ret_24h": eth_ret_24h,
    }
    return pd.Series(feats), close


# ── Model training ─────────────────────────────────────────────────────────────

def train_model(parquet: str, symbols: list[str], lgb_params: dict,
                train_days: int = TRAIN_DAYS) -> lgb.LGBMClassifier:
    """Train a single label_dz binary classifier on recent parquet data."""
    cutoff     = pd.Timestamp.now() - pd.Timedelta(days=train_days)
    val_cutoff = pd.Timestamp.now() - pd.Timedelta(days=14)

    needed = list(dict.fromkeys(FEATURE_COLS_ALL + ["label_dz", "timestamp", "symbol"]))

    print(f"  Loading parquet from {cutoff.date()} onward...")
    df = pd.read_parquet(parquet, columns=needed,
                         filters=[("timestamp", ">=", cutoff)])
    df = df[df["symbol"].isin(symbols)]
    if len(df) == 0:
        raise RuntimeError("No training data found for the given symbols/cutoff.")

    df       = df[df["label_dz"].notna()]
    train_df = df[df["timestamp"] < val_cutoff]
    val_df   = df[df["timestamp"] >= val_cutoff]

    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError(
            f"Train/val split produced empty sets "
            f"(train={len(train_df)}, val={len(val_df)}). "
            "Try increasing TRAIN_DAYS."
        )

    X_tr  = np.nan_to_num(train_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr  = train_df["label_dz"].values.astype(int)
    X_val = np.nan_to_num(val_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_val = val_df["label_dz"].values.astype(int)

    pos_rate = float(y_tr.mean())
    scale_pw = (1 - pos_rate) / (pos_rate + 1e-9)

    print(f"  Training: {len(X_tr):,} rows  val: {len(X_val):,}  pos_rate={pos_rate:.3f}")
    model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.log_evaluation(-1),
                             lgb.early_stopping(20, verbose=False)])
    print("  Model trained.")
    return model


# ── State persistence ──────────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"open_positions": {}, "last_retrain": None}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ── Trade logging ──────────────────────────────────────────────────────────────

def log_trade(row: dict):
    df     = pd.DataFrame([row])
    header = not TRADES_FILE.exists()
    df.to_csv(TRADES_FILE, mode="a", index=False, header=header)


# ── Bar timing ─────────────────────────────────────────────────────────────────

def seconds_until_next_bar() -> float:
    now    = datetime.now(timezone.utc)
    target = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    return max((target - now).total_seconds(), 0)


# ── Main loop ──────────────────────────────────────────────────────────────────

def run(threshold: float, dry_run: bool, top_n: int | None,
        symbols_file: str | None = None,
        horizon: int | None = None, fee_pct: float | None = None,
        max_positions: int = MAX_POSITIONS):
    _horizon = horizon if horizon is not None else HORIZON
    _fee_pct = fee_pct if fee_pct is not None else FEE_PCT
    fee_log  = 2 * np.log(1 + _fee_pct)

    print(f"Paper trader 3-bar  |  horizon={_horizon}  threshold={threshold}"
          f"  fee={_fee_pct*100:.2f}%/side  dry_run={dry_run}")

    parquet    = config.PARQUET
    lgb_n_jobs = max(1, (os.cpu_count() or 4) // 2)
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
        n_jobs            = lgb_n_jobs,
        verbose           = -1,
    )

    # ── Symbol selection ──────────────────────────────────────────────────────
    if symbols_file is not None:
        with open(symbols_file) as f:
            symbols = [line.strip() for line in f if line.strip()]
        print(f"\nLoaded {len(symbols)} symbols from {symbols_file}: {symbols}")
    else:
        print(f"\nReading symbol list from {parquet}...")
        meta = pd.read_parquet(parquet, columns=["symbol", "spread_mean"])
        spread_med = meta.groupby("symbol")["spread_mean"].median()
        del meta

        liquid = spread_med[spread_med <= MAX_SPREAD_LIVE].sort_index().index.tolist()
        print(f"Symbols with spread <= {MAX_SPREAD_LIVE}: {len(liquid)}")

        n_cap = top_n if top_n is not None else MAX_SYMBOLS_DEF
        if len(liquid) > n_cap:
            print(f"Capping at {n_cap} symbols (pass --top-n to change).")
            symbols = liquid[:n_cap]
        else:
            symbols = liquid

    est_secs = len(symbols) * 2 * API_DELAY
    print(f"Trading {len(symbols)} symbols. Estimated time per bar: ~{est_secs:.0f}s")
    if est_secs > 55:
        print("  WARNING: loop may exceed 1-minute bar. Reduce --top-n or lower API_DELAY.")

    # ── Initial training ──────────────────────────────────────────────────────
    state = load_state()
    print("\nTraining model on recent parquet data...")
    model        = train_model(parquet, symbols, lgb_params)
    last_retrain = datetime.now(timezone.utc)
    state["last_retrain"] = last_retrain.isoformat()
    save_state(state)

    # ── Seed ETH OHLC cache ───────────────────────────────────────────────────
    eth_cache: deque = deque(maxlen=ETH_CACHE_MAX)
    eth_logged = Path("/home/severin/Kraken1m/ETHUSD.csv")
    if eth_logged.exists():
        print(f"Seeding ETH cache from logged file ({eth_logged})...")
        eth_init = pd.read_csv(eth_logged, parse_dates=["timestamp"])
        eth_init = eth_init.rename(columns=str.lower)
        eth_init = eth_init.tail(ETH_CACHE_MAX).reset_index(drop=True)
        for _, row in eth_init.iloc[:-1].iterrows():
            eth_cache.append(row.to_dict())
    else:
        print("Seeding ETH cache from API (up to 720 bars)...")
        time.sleep(API_DELAY)
        eth_init = fetch_ohlc("ETHUSD", count=720)
        if eth_init is not None:
            for _, row in eth_init.iloc[:-1].iterrows():
                eth_cache.append(row.to_dict())
    if eth_cache:
        print(f"  ETH cache seeded: {len(eth_cache)} bars "
              f"(eth_ret_24h {'ready' if len(eth_cache) >= 1441 else f'available after {1441 - len(eth_cache)} more bars'})")
    else:
        print("  WARNING: Could not seed ETH cache. ETH regime features will be 0.")

    print(f"\nOpen positions on startup: {list(state['open_positions'].keys()) or 'none'}")
    print(f"Trade log: {TRADES_FILE}")
    print("\nWaiting for next bar...\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        wait = seconds_until_next_bar()
        print(f"  Sleeping {wait:.0f}s until next 1-min bar...", flush=True)
        time.sleep(wait)

        bar_time = datetime.now(timezone.utc)
        print(f"\n{'='*60}")
        print(f"Bar: {bar_time.strftime('%Y-%m-%d %H:%M UTC')}")

        # ── Retrain check ─────────────────────────────────────────────────────
        if (bar_time - last_retrain).days >= RETRAIN_DAYS:
            print("Retraining model...")
            try:
                model        = train_model(parquet, symbols, lgb_params)
                last_retrain = bar_time
                state["last_retrain"] = last_retrain.isoformat()
                save_state(state)
            except Exception as e:
                print(f"  Retrain failed: {e} — continuing with existing model")

        # ── Update ETH cache ──────────────────────────────────────────────────
        time.sleep(API_DELAY)
        eth_fresh = fetch_ohlc("ETHUSD", count=5)
        if eth_fresh is not None and len(eth_fresh) >= 2:
            bar = eth_fresh.iloc[-2].to_dict()
            if not eth_cache or bar["timestamp"] != eth_cache[-1]["timestamp"]:
                eth_cache.append(bar)

        n_eth = len(eth_cache)
        print(f"  ETH cache: {n_eth} bars"
              + (f" (eth_ret_24h in {1441 - n_eth} bars)" if n_eth < 1441 else ""))

        # ── Exit matured positions ─────────────────────────────────────────────
        open_pos = state["open_positions"]
        n_exit   = 0

        for symbol in list(open_pos.keys()):
            pos = open_pos[symbol]
            pos["bars_held"] = pos.get("bars_held", 0) + 1

            if pos["bars_held"] < _horizon:
                continue   # not yet time to exit

            time.sleep(API_DELAY)
            ticker     = fetch_ticker_bid_ask(symbol)
            fill_price = (ticker[0] if ticker is not None   # bid
                          else pos["entry_close"])

            gross = np.log(fill_price / pos["entry_price"])
            net   = gross - fee_log
            pct   = np.expm1(net) * 100

            log_trade({
                "symbol":      symbol,
                "side":        "exit",
                "bar_time":    bar_time.isoformat(),
                "fill_price":  fill_price,
                "entry_price": pos["entry_price"],
                "bars_held":   pos["bars_held"],
                "gross_pct":   round(np.expm1(gross) * 100, 4),
                "net_pct":     round(pct, 4),
                "entry_proba": pos.get("entry_proba", float("nan")),
                "dry_run":     dry_run,
            })
            del open_pos[symbol]
            save_state(state)
            n_exit += 1
            sign = "+" if pct >= 0 else ""
            print(f"  EXIT  {symbol:15s}  {sign}{pct:.3f}%  ({pos['bars_held']} bars)")

        # ── Entry scan ────────────────────────────────────────────────────────
        n_scored  = 0
        n_signals = 0
        n_entry   = 0

        slots = max_positions - len(open_pos)

        # Phase 1: score all eligible symbols, collect signals above threshold
        candidates = []   # (proba, symbol, close_price)
        for symbol in symbols:
            if symbol in open_pos:
                continue

            time.sleep(API_DELAY)
            ohlc = fetch_ohlc(symbol)
            if ohlc is None or len(ohlc) < 70:
                continue

            time.sleep(API_DELAY)
            spread = fetch_spread_mean(symbol)

            if spread is not None and spread > MAX_SPREAD_LIVE:
                continue   # skip — live spread too wide to trade profitably

            time.sleep(API_DELAY)
            micro = fetch_micro_features(symbol)

            feat_series, close_price = compute_features(ohlc, spread, eth_cache, micro)
            if feat_series is None:
                continue

            feat_vec = np.nan_to_num(
                feat_series[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0
            ).reshape(1, -1)

            entry_proba = float(model.predict_proba(feat_vec)[0, 1])
            n_scored += 1

            if entry_proba >= threshold:
                candidates.append((entry_proba, symbol, close_price))
                n_signals += 1

        # Phase 2: enter only the top-proba signals up to available slots
        candidates.sort(key=lambda x: -x[0])
        if slots > 0 and len(candidates) > slots:
            print(f"  {len(candidates)} signals, {slots} slot(s) available — taking top {slots} by proba")
        for entry_proba, symbol, close_price in candidates[:slots]:
            time.sleep(API_DELAY)
            ticker     = fetch_ticker_bid_ask(symbol)
            fill_price = (ticker[1] if ticker is not None else close_price)

            log_trade({
                "symbol":      symbol,
                "side":        "entry",
                "bar_time":    bar_time.isoformat(),
                "fill_price":  fill_price,
                "entry_price": fill_price,
                "bars_held":   0,
                "gross_pct":   0.0,
                "net_pct":     0.0,
                "entry_proba": round(entry_proba, 4),
                "dry_run":     dry_run,
            })

            open_pos[symbol] = {
                "entry_price": fill_price,
                "entry_close": close_price,
                "entry_time":  bar_time.isoformat(),
                "bars_held":   0,
                "entry_proba": round(entry_proba, 4),
            }
            save_state(state)
            n_entry += 1
            print(f"  ENTRY {symbol:15s}  @ {fill_price:.6g}  (proba={entry_proba:.3f})")

        state["open_positions"] = open_pos
        save_state(state)

        # ── Bar summary ───────────────────────────────────────────────────────
        print(f"\n  Scored: {n_scored}  Signals: {n_signals}  "
              f"Entries: {n_entry}  Exits: {n_exit}  Open: {len(open_pos)}")

        if TRADES_FILE.exists():
            try:
                tdf   = pd.read_csv(TRADES_FILE)
                exits = tdf[tdf["side"] == "exit"].copy()
                exits["net_pct"] = pd.to_numeric(exits["net_pct"], errors="coerce")
                pnl   = exits["net_pct"].dropna().values
                if len(pnl):
                    wr = (pnl > 0).mean()
                    print(f"  Closed trades: {len(pnl)}  WR={wr:.0%}  "
                          f"mean={pnl.mean():+.3f}%  cumsum={pnl.sum():+.2f}%")
            except Exception:
                pass


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3-bar LightGBM paper trader")
    parser.add_argument("--threshold", type=float, default=ENTRY_THRESHOLD,
                        help=f"Entry probability threshold (default {ENTRY_THRESHOLD})")
    parser.add_argument("--top-n", type=int, default=None,
                        help=f"Max symbols to trade (default {MAX_SYMBOLS_DEF}). "
                             "More symbols = longer bar processing time.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run normally but flag all logged trades with dry_run=True. "
                             "Positions are still tracked in state so PnL can be measured.")
    parser.add_argument("--symbols-file", default=None,
                        help="Path to newline-separated symbol list (e.g. data/profitable_symbols.txt). "
                             "Overrides spread-filter selection.")
    parser.add_argument("--horizon", type=int, default=None,
                        help="Exit horizon in bars (default: config.HORIZON). "
                             "Must match the parquet the model was trained on.")
    parser.add_argument("--fee-pct", type=float, default=None,
                        help="Taker fee per side as fraction (default: config fee_pct). "
                             "Kraken taker = 0.004.")
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS,
                        help=f"Max concurrent open positions (default {MAX_POSITIONS}). "
                             "When more signals fire than slots, takes highest-proba ones.")
    args = parser.parse_args()

    try:
        run(threshold=args.threshold, dry_run=args.dry_run, top_n=args.top_n,
            symbols_file=args.symbols_file,
            horizon=args.horizon, fee_pct=args.fee_pct,
            max_positions=args.max_positions)
    except KeyboardInterrupt:
        print("\nStopped.")
