"""
Paper trader — limit order entry via Kraken CLI.

Uses the same LightGBM scoring as paper_trader_3bar.py but enters via
limit orders posted at mid price (maker fee) and exits at market (taker fee).

Order lifecycle per position:
  pending  → limit posted, waiting for fill (up to FILL_BARS bars)
  filled   → order filled, counting bars until horizon exit
  (expired) → cancelled if not filled within FILL_BARS bars

Fees:
  Entry: maker 0.25%/side
  Exit:  taker 0.40%/side
  Total: 0.65% round trip

Usage:
    python paper_trader_limit.py --symbols-file data/profitable_symbols.txt
    python paper_trader_limit.py --symbols-file data/profitable_symbols.txt --threshold 0.75
    python paper_trader_limit.py --symbols-file data/profitable_symbols.txt --dry-run
"""

import os, sys, json, time, warnings, argparse, subprocess
warnings.filterwarnings("ignore", message="X does not have valid feature names")
from datetime import datetime, timezone, timedelta
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta  # noqa
import lightgbm as lgb
import requests

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS_ALL
import config

# ── Constants ──────────────────────────────────────────────────────────────────

HORIZON         = config.HORIZON
ENTRY_THRESHOLD = 0.75
MAKER_FEE_PCT   = 0.0025   # 0.25% Kraken maker
TAKER_FEE_PCT   = 0.004    # 0.40% Kraken taker
FEE_LOG         = np.log(1 + MAKER_FEE_PCT) + np.log(1 + TAKER_FEE_PCT)

TRAIN_DAYS      = config.LGBM_TRAIN_DAYS
RETRAIN_DAYS    = 14

OHLC_BARS       = 200
ETH_CACHE_MAX   = 1441
MAX_SPREAD_LIVE = 0.005
MAX_POSITIONS   = 3
FILL_BARS       = 3        # cancel limit if not filled within this many bars
POSITION_USD    = 300.0    # USD per position (adjust to your paper balance)

KRAKEN_CLI  = str(Path.home() / ".cargo/bin/kraken")
STATE_FILE  = Path(__file__).parent / "paper_trader_limit_state.json"
TRADES_FILE = Path(__file__).parent / "paper_trader_limit_trades.csv"

KRAKEN_BASE     = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 10
API_DELAY       = 0.34


# ── Kraken CLI helpers ─────────────────────────────────────────────────────────

def _cli(*args) -> dict | list | None:
    """Run a kraken CLI command, return parsed JSON or None on error."""
    try:
        result = subprocess.run(
            [KRAKEN_CLI] + list(args) + ["--output", "json"],
            capture_output=True, text=True, timeout=15
        )
        if result.returncode != 0:
            print(f"  CLI error: {result.stderr.strip()[:120]}")
            return None
        return json.loads(result.stdout)
    except Exception as e:
        print(f"  CLI exception: {e}")
        return None


def place_limit_buy(symbol: str, volume: float, price: float) -> str | None:
    """Post a paper limit buy. Returns order_id or None on failure."""
    result = _cli("paper", "buy", symbol, f"{volume:.8f}",
                  "--type", "limit", "--price", f"{price:.10f}")
    if result and "order_id" in result:
        return result["order_id"]
    return None


def market_sell(symbol: str, volume: float) -> float | None:
    """Execute a paper market sell. Returns fill price or None."""
    result = _cli("paper", "sell", symbol, f"{volume:.8f}", "--type", "market")
    if result and "price" in result:
        return float(result["price"])
    # Fall back to ticker bid
    return None


def cancel_order(order_id: str):
    """Cancel a paper limit order."""
    try:
        subprocess.run(
            [KRAKEN_CLI, "paper", "cancel", order_id, "--yes"],
            capture_output=True, text=True, timeout=20
        )
    except subprocess.TimeoutExpired:
        print(f"  [warn] cancel timed out for {order_id}")


def get_open_order_ids() -> set:
    """Return set of currently open paper order IDs."""
    result = _cli("paper", "orders")
    if result and "open_orders" in result:
        return {o["id"] for o in result["open_orders"]}
    return set()


def get_filled_trades() -> dict:
    """
    Return dict mapping order_id → fill info for all filled paper trades.
    """
    result = _cli("paper", "history")
    if not result or "trades" not in result:
        return {}
    fills = {}
    for t in result["trades"]:
        oid = t.get("order_id") or t.get("id")
        if oid:
            fills[oid] = t
    return fills


def get_paper_balance() -> float:
    """Return available USD balance in paper account."""
    result = _cli("paper", "balance")
    if result and "balances" in result:
        usd = result["balances"].get("USD", {})
        return float(usd.get("available", 0))
    return 0.0


# ── Kraken REST helpers (same as paper_trader_3bar) ───────────────────────────

def fetch_ohlc(symbol: str, interval: int = 1,
               count: int = OHLC_BARS) -> pd.DataFrame | None:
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

        t = pd.DataFrame(rows, columns=["price", "volume", "timestamp",
                                         "buysell", "marketlimit", "misc", "trade_id"])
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
            "spread_std":      0.0,
            "trade_imbalance": float(r["trade_imbalance"]) if not pd.isna(r["trade_imbalance"]) else 0.0,
            "buy_vol_norm":    float(r["buy_vol_norm"])    if not pd.isna(r["buy_vol_norm"])    else 0.0,
            "sell_vol_norm":   float(r["sell_vol_norm"])   if not pd.isna(r["sell_vol_norm"])   else 0.0,
            "market_ratio":    float(r["market_ratio"])    if not pd.isna(r["market_ratio"])    else 0.0,
            "n_trades_norm":   float(r["n_trades_norm"])   if not pd.isna(r["n_trades_norm"])   else 0.0,
        }
    except Exception:
        return zeros


# ── Feature computation ────────────────────────────────────────────────────────

def compute_features(ohlc, spread, eth_cache, micro=None):
    if len(ohlc) < 70:
        return None, None

    df = ohlc.iloc[:-1].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df.ta.atr(length=14, append=True)
        df.ta.ema(length=20, append=True)
        df.ta.ema(length=50, append=True)
        df.ta.macd(append=True)
        df.ta.bbands(length=20, append=True)

    row   = df.iloc[-1]
    close = float(row["close"])
    atr   = row.get("ATRr_14", np.nan)
    if pd.isna(atr) or atr == 0:
        return None, None

    def _get(col, default=np.nan):
        v = row.get(col, default)
        return float(v) if not pd.isna(v) else default

    bbb_col = next((c for c in df.columns if c.startswith("BBB_")), None)
    bbb_val = (float(df.iloc[-1][bbb_col])
               if bbb_col and not pd.isna(df.iloc[-1][bbb_col]) else np.nan)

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

    # Intra-bar range features
    hl_range      = max(float(row["high"]) - float(row["low"]), 0.0)
    range_pct     = hl_range / close if close > 0 else 0.0
    range_series  = ((df["high"] - df["low"]).clip(lower=0) / df["close"].replace(0, np.nan))
    range_ma20    = float(range_series.rolling(20, min_periods=1).mean().iloc[-1])
    range_ratio   = range_pct / range_ma20 if range_ma20 > 0 else 1.0
    close_pos     = (close - float(row["low"])) / (hl_range + 1e-12)

    feats = {
        "ATR_pct":            float(atr) / close,
        "BBB_20_2.0_2.0":     bbb_val,
        "EMA_20_rel":         (_get("EMA_20", close) - close) / close,
        "EMA_50_rel":         (_get("EMA_50", close) - close) / close,
        "MACD_12_26_9_norm":  _get("MACD_12_26_9",  0.0) / close,
        "MACDh_12_26_9_norm": _get("MACDh_12_26_9", 0.0) / close,
        "MACDs_12_26_9_norm": _get("MACDs_12_26_9", 0.0) / close,
        "range_pct":          range_pct,
        "range_ma20":         range_ma20,
        "range_ratio":        range_ratio,
        "close_position":     close_pos,
        "spread_mean":     spread if spread is not None else np.nan,
        "spread_std":      micro.get("spread_std",      0.0) if micro else 0.0,
        "trade_imbalance": micro.get("trade_imbalance", 0.0) if micro else 0.0,
        "buy_vol_norm":    micro.get("buy_vol_norm",    0.0) if micro else 0.0,
        "sell_vol_norm":   micro.get("sell_vol_norm",   0.0) if micro else 0.0,
        "market_ratio":    micro.get("market_ratio",    0.0) if micro else 0.0,
        "n_trades_norm":   micro.get("n_trades_norm",   0.0) if micro else 0.0,
        "eth_ret_1h":  eth_ret_1h,
        "eth_ret_4h":  eth_ret_4h,
        "eth_ret_24h": eth_ret_24h,
    }
    return pd.Series(feats), close


# ── Model training ─────────────────────────────────────────────────────────────

def train_model(parquet, symbols, lgb_params):
    cutoff     = pd.Timestamp.now() - pd.Timedelta(days=TRAIN_DAYS)
    val_cutoff = pd.Timestamp.now() - pd.Timedelta(days=14)
    needed     = list(dict.fromkeys(FEATURE_COLS_ALL + ["label_dz", "timestamp", "symbol"]))

    print(f"  Loading parquet from {cutoff.date()} onward...")
    df = pd.read_parquet(parquet, columns=needed,
                         filters=[("timestamp", ">=", cutoff)])
    df = df[df["symbol"].isin(symbols)]
    df = df[df["label_dz"].notna()]

    train_df = df[df["timestamp"] < val_cutoff]
    val_df   = df[df["timestamp"] >= val_cutoff]

    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError(f"Train/val split empty (train={len(train_df)}, val={len(val_df)})")

    X_tr  = np.nan_to_num(train_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr  = train_df["label_dz"].values.astype(int)
    X_val = np.nan_to_num(val_df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_val = val_df["label_dz"].values.astype(int)

    pos_rate  = float(y_tr.mean())
    scale_pw  = (1 - pos_rate) / (pos_rate + 1e-9)
    print(f"  Train: {len(X_tr):,}  val: {len(X_val):,}  pos_rate={pos_rate:.3f}")

    model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.log_evaluation(-1),
                             lgb.early_stopping(20, verbose=False)])
    print("  Model trained.")
    return model


# ── State / trade logging ──────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"open_positions": {}, "last_retrain": None}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def log_trade(row: dict):
    df     = pd.DataFrame([row])
    header = not TRADES_FILE.exists()
    df.to_csv(TRADES_FILE, mode="a", index=False, header=header)


def seconds_until_next_bar() -> float:
    now    = datetime.now(timezone.utc)
    target = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    return max((target - now).total_seconds(), 0)


# ── Main loop ──────────────────────────────────────────────────────────────────

def run(threshold: float, dry_run: bool, symbols_file: str | None,
        top_n: int | None, max_positions: int):

    print(f"Paper trader (limit orders)  |  horizon={HORIZON}  threshold={threshold}")
    print(f"  maker={MAKER_FEE_PCT*100:.2f}%  taker={TAKER_FEE_PCT*100:.2f}%  "
          f"position_usd=${POSITION_USD:.0f}  dry_run={dry_run}")

    parquet    = config.PARQUET
    lgb_n_jobs = max(1, (os.cpu_count() or 4) // 2)
    lgb_params = dict(
        objective="binary", metric="auc",
        n_estimators=config.LGBM_N_ESTIMATORS,
        learning_rate=config.LGBM_LEARNING_RATE,
        num_leaves=config.LGBM_NUM_LEAVES,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        n_jobs=lgb_n_jobs, verbose=-1,
    )

    # ── Symbol selection ──────────────────────────────────────────────────────
    if symbols_file is not None:
        with open(symbols_file) as f:
            symbols = [l.strip() for l in f if l.strip()]
        print(f"\nLoaded {len(symbols)} symbols from {symbols_file}")
    else:
        meta      = pd.read_parquet(parquet, columns=["symbol", "spread_mean"])
        spread_med = meta.groupby("symbol")["spread_mean"].median()
        liquid    = spread_med[spread_med <= MAX_SPREAD_LIVE].sort_index().index.tolist()
        n_cap     = top_n or MAX_POSITIONS * 10
        symbols   = liquid[:n_cap]
        print(f"\n{len(symbols)} symbols selected by spread filter")

    # ── Initial training ──────────────────────────────────────────────────────
    state = load_state()
    print("\nTraining model...")
    model        = train_model(parquet, symbols, lgb_params)
    last_retrain = datetime.now(timezone.utc)
    state["last_retrain"] = last_retrain.isoformat()
    save_state(state)

    # ── Seed ETH cache ────────────────────────────────────────────────────────
    eth_cache: deque = deque(maxlen=ETH_CACHE_MAX)
    eth_logged = Path("/home/severin/Kraken1m/ETHUSD.csv")
    if eth_logged.exists():
        print(f"Seeding ETH cache from {eth_logged}...")
        eth_init = pd.read_csv(eth_logged, parse_dates=["timestamp"])
        eth_init = eth_init.rename(columns=str.lower).tail(ETH_CACHE_MAX).reset_index(drop=True)
        for _, row in eth_init.iloc[:-1].iterrows():
            eth_cache.append(row.to_dict())
    else:
        print("Seeding ETH cache from API...")
        time.sleep(API_DELAY)
        eth_init = fetch_ohlc("ETHUSD", count=720)
        if eth_init is not None:
            for _, row in eth_init.iloc[:-1].iterrows():
                eth_cache.append(row.to_dict())
    print(f"  ETH cache: {len(eth_cache)} bars "
          f"({'ready' if len(eth_cache) >= 1441 else f'{1441-len(eth_cache)} until eth_ret_24h'})")

    bal = get_paper_balance()
    print(f"  Paper balance: ${bal:,.2f} USD")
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
                print(f"  Retrain failed: {e}")

        # ── Update ETH cache ──────────────────────────────────────────────────
        time.sleep(API_DELAY)
        eth_fresh = fetch_ohlc("ETHUSD", count=5)
        if eth_fresh is not None and len(eth_fresh) >= 2:
            bar = eth_fresh.iloc[-2].to_dict()
            if not eth_cache or bar["timestamp"] != eth_cache[-1]["timestamp"]:
                eth_cache.append(bar)

        n_eth = len(eth_cache)
        print(f"  ETH cache: {n_eth} bars"
              + (f" (eth_ret_24h in {1441-n_eth} bars)" if n_eth < 1441 else ""))

        # ── Check fills and process positions ─────────────────────────────────
        open_pos      = state["open_positions"]
        open_order_ids = get_open_order_ids()
        filled_trades  = get_filled_trades()
        n_exit = 0

        for symbol in list(open_pos.keys()):
            pos = open_pos[symbol]
            status = pos.get("status", "filled")   # legacy positions assumed filled

            if status == "pending":
                order_id = pos["order_id"]

                if order_id not in open_order_ids:
                    # Order left open orders — check if filled or expired
                    if order_id in filled_trades:
                        fill = filled_trades[order_id]
                        fill_price = float(fill.get("price", pos["limit_price"]))
                        pos["status"]      = "filled"
                        pos["entry_price"] = fill_price
                        pos["bars_held"]   = 0
                        save_state(state)
                        print(f"  FILLED {symbol:15s}  @ {fill_price:.6g}  (limit={pos['limit_price']:.6g})")
                    else:
                        # Cancelled externally or expired — remove
                        del open_pos[symbol]
                        save_state(state)
                        print(f"  EXPIRED {symbol:15s}  (order {order_id} gone, not in fills)")
                    continue

                # Still pending — check if we should cancel
                pos["bars_pending"] = pos.get("bars_pending", 0) + 1
                if pos["bars_pending"] >= FILL_BARS:
                    if not dry_run:
                        cancel_order(order_id)
                    del open_pos[symbol]
                    save_state(state)
                    print(f"  CANCEL {symbol:15s}  (no fill after {FILL_BARS} bars)")
                else:
                    save_state(state)
                    print(f"  WAIT   {symbol:15s}  (pending {pos['bars_pending']}/{FILL_BARS})")

            elif status == "filled":
                pos["bars_held"] = pos.get("bars_held", 0) + 1

                if pos["bars_held"] < HORIZON:
                    continue

                # Exit at market
                time.sleep(API_DELAY)
                ticker     = fetch_ticker_bid_ask(symbol)
                fill_price = ticker[0] if ticker is not None else pos["entry_price"]

                if not dry_run and pos.get("volume"):
                    cli_price = market_sell(symbol, pos["volume"])
                    if cli_price is not None:
                        fill_price = cli_price

                gross = np.log(fill_price / pos["entry_price"])
                net   = gross - FEE_LOG
                pct   = np.expm1(net) * 100

                log_trade({
                    "symbol":      symbol,
                    "side":        "exit",
                    "bar_time":    bar_time.isoformat(),
                    "fill_price":  fill_price,
                    "entry_price": pos["entry_price"],
                    "limit_price": pos.get("limit_price"),
                    "bars_held":   pos["bars_held"],
                    "gross_pct":   round(np.expm1(gross) * 100, 4),
                    "net_pct":     round(pct, 4),
                    "entry_proba": pos.get("entry_proba"),
                    "dry_run":     dry_run,
                })
                del open_pos[symbol]
                save_state(state)
                n_exit += 1
                sign = "+" if pct >= 0 else ""
                print(f"  EXIT   {symbol:15s}  {sign}{pct:.3f}%  ({pos['bars_held']} bars)")

        # ── Entry scan ────────────────────────────────────────────────────────
        n_scored  = 0
        n_signals = 0
        n_entry   = 0
        slots     = max_positions - len(open_pos)

        candidates = []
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
                continue

            time.sleep(API_DELAY)
            micro = fetch_micro_features(symbol)

            feat_series, close_price = compute_features(ohlc, spread, eth_cache, micro)
            if feat_series is None:
                continue

            feat_vec    = np.nan_to_num(
                feat_series[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0
            ).reshape(1, -1)
            entry_proba = float(model.predict_proba(feat_vec)[0, 1])
            n_scored   += 1

            if entry_proba >= threshold:
                candidates.append((entry_proba, symbol, close_price, spread))
                n_signals += 1

        candidates.sort(key=lambda x: -x[0])
        if slots > 0 and len(candidates) > slots:
            print(f"  {len(candidates)} signals, {slots} slot(s) — taking top {slots} by proba")

        for entry_proba, symbol, close_price, spread in candidates[:slots]:
            # Limit price = mid (bid + spread/2 ≈ close)
            time.sleep(API_DELAY)
            ticker      = fetch_ticker_bid_ask(symbol)
            if ticker is not None:
                bid, ask    = ticker
                limit_price = (bid + ask) / 2
            else:
                limit_price = close_price

            volume = POSITION_USD / limit_price if limit_price > 0 else 0
            if volume <= 0:
                continue

            order_id = None
            if not dry_run:
                order_id = place_limit_buy(symbol, volume, limit_price)

            if order_id or dry_run:
                open_pos[symbol] = {
                    "status":       "pending" if not dry_run else "filled",
                    "order_id":     order_id or f"DRY-{symbol}",
                    "limit_price":  limit_price,
                    "entry_price":  limit_price,   # assumed fill at limit
                    "entry_close":  close_price,
                    "entry_time":   bar_time.isoformat(),
                    "bars_pending": 0,
                    "bars_held":    0,
                    "volume":       volume,
                    "entry_proba":  round(entry_proba, 4),
                }
                save_state(state)
                n_entry += 1
                print(f"  ORDER  {symbol:15s}  limit={limit_price:.6g}  "
                      f"vol={volume:.2f}  (proba={entry_proba:.3f})"
                      + (" [DRY]" if dry_run else ""))

        state["open_positions"] = open_pos
        save_state(state)

        # ── Bar summary ───────────────────────────────────────────────────────
        pending = sum(1 for p in open_pos.values() if p.get("status") == "pending")
        filled  = sum(1 for p in open_pos.values() if p.get("status") == "filled")
        print(f"\n  Scored: {n_scored}  Signals: {n_signals}  "
              f"Orders: {n_entry}  Exits: {n_exit}  "
              f"Pending: {pending}  Holding: {filled}")

        if TRADES_FILE.exists():
            try:
                tdf   = pd.read_csv(TRADES_FILE)
                exits = tdf[tdf["side"] == "exit"].copy()
                exits["net_pct"] = pd.to_numeric(exits["net_pct"], errors="coerce")
                pnl   = exits["net_pct"].dropna().values
                if len(pnl):
                    wr = (pnl > 0).mean()
                    print(f"  Closed: {len(pnl)}  WR={wr:.0%}  "
                          f"mean={pnl.mean():+.3f}%  cumsum={pnl.sum():+.2f}%")
            except Exception:
                pass


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Limit order paper trader")
    parser.add_argument("--threshold",     type=float, default=ENTRY_THRESHOLD)
    parser.add_argument("--symbols-file",  default=None)
    parser.add_argument("--top-n",         type=int,   default=None)
    parser.add_argument("--max-positions", type=int,   default=MAX_POSITIONS)
    parser.add_argument("--dry-run",       action="store_true")
    args = parser.parse_args()

    try:
        run(threshold=args.threshold, dry_run=args.dry_run,
            symbols_file=args.symbols_file, top_n=args.top_n,
            max_positions=args.max_positions)
    except KeyboardInterrupt:
        print("\nStopped.")
