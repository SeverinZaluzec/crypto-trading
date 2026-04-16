"""
Paper trader — runs the swing LGBM strategy live against Kraken REST.

On startup:
  - Loads the parquet, trains entry + exit models on the most recent TRAIN_DAYS days.
  - Loads any open positions from state file (crash-safe).

Every 30-min bar:
  - Fetches OHLCV from Kraken REST for each symbol, computes features.
  - Scores open positions with exit model → if threshold exceeded, logs fill.
  - Scores remaining symbols with entry model → if threshold exceeded, logs fill.
  - Fill price = ticker mid-price after a random SIGNAL_DELAY_S delay.

Retrains models every RETRAIN_DAYS.

Usage:
    python paper_trader.py
    python paper_trader.py --exit-threshold 0.70
    python paper_trader.py --dry-run   (score only, never record trades)
"""

import os, sys, json, time, warnings, argparse
warnings.filterwarnings("ignore", message="X does not have valid feature names")
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta  # noqa — attaches .ta accessor
import lightgbm as lgb
import requests

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import FEATURE_COLS_ALL
from experimental.add_swing_labels import _apply_group as _swing_apply_group
import config

# ── Constants ─────────────────────────────────────────────────────────────────

ENTRY_LABEL_COL  = "label_swing_entry"
EXIT_LABEL_COL   = "label_swing_exit"
ENTRY_THRESHOLD  = 0.65
MIN_HOLD_BARS    = 5          # bars — don't allow exit before this many bars held
MAX_HORIZON      = 300        # bars — safety-net exit
HOLD_SAMPLE_RATIO = 3
FEE_PCT          = 0.004

TRAIN_DAYS       = 120        # days of parquet history to train on
RETRAIN_DAYS     = 14         # retrain every N days
OHLC_BARS        = 150        # REST bars to fetch per symbol (warmup for EMA_50)
OHLC_INTERVAL    = 1          # bar size in minutes — model trained on 1-min bars

STATE_FILE   = Path(__file__).parent / "paper_trader_state.json"
TRADES_FILE  = Path(__file__).parent / "paper_trader_trades.csv"
BAR_LOG_FILE = Path(__file__).parent / "paper_trader_bars.csv"

KRAKEN_BASE = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 10


# ── Kraken REST helpers ───────────────────────────────────────────────────────

def fetch_ohlc(symbol: str, interval: int = OHLC_INTERVAL,
               count: int = OHLC_BARS) -> pd.DataFrame | None:
    """Return the last `count` closed OHLC bars (second-to-last is the most recent closed bar)."""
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
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df = df.tail(count).reset_index(drop=True)
        return df
    except Exception:
        return None


def fetch_ticker_bid_ask(symbol: str) -> tuple[float, float] | None:
    """Return (bid, ask) from the Kraken ticker."""
    try:
        resp = requests.get(f"{KRAKEN_BASE}/Ticker",
                            params={"pair": symbol},
                            timeout=REQUEST_TIMEOUT)
        data = resp.json()
        if data.get("error"):
            return None
        key = list(data["result"].keys())[0]
        bid = float(data["result"][key]["b"][0])
        ask = float(data["result"][key]["a"][0])
        return bid, ask
    except Exception:
        return None


def fetch_spread_mean(symbol: str) -> float | None:
    """Return most recent spread as (ask-bid)/mid, consistent with parquet spread_mean."""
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
        if mid == 0:
            return None
        return (ask - bid) / mid
    except Exception:
        return None


# ── Feature computation ───────────────────────────────────────────────────────

def compute_features(ohlc: pd.DataFrame, spread: float | None = None) -> tuple[pd.Series | None, float | None]:
    """
    Compute FEATURE_COLS_ALL for the most recent CLOSED bar.
    The last bar in the REST response is still forming; use [-2].

    Returns (feature_series, close_price) or (None, None) if warmup insufficient.
    """
    if len(ohlc) < 60:
        return None, None

    df = ohlc.iloc[:-1].copy()  # drop the still-forming bar

    df.ta.atr(length=14, append=True)
    df.ta.ema(length=20, append=True)
    df.ta.ema(length=50, append=True)
    df.ta.macd(append=True)
    df.ta.bbands(length=20, append=True)

    row = df.iloc[-1]
    close = float(row["close"])

    atr = row.get("ATRr_14", np.nan)
    if pd.isna(atr) or atr == 0:
        return None, None

    def _get(col, default=np.nan):
        v = row.get(col, default)
        return float(v) if not pd.isna(v) else default

    feats = {
        "ATR_pct":            atr / close,
        "BBB_20_2.0_2.0":     _get("BBB_20_2.0_2.0"),
        "EMA_20_rel":         (_get("EMA_20", close) - close) / close,
        "EMA_50_rel":         (_get("EMA_50", close) - close) / close,
        "MACD_12_26_9_norm":  _get("MACD_12_26_9", 0.0) / close,
        "MACDh_12_26_9_norm": _get("MACDh_12_26_9", 0.0) / close,
        "MACDs_12_26_9_norm": _get("MACDs_12_26_9", 0.0) / close,
        "spread_mean":        spread if spread is not None else np.nan,
    }
    return pd.Series(feats), close


# ── Model training ────────────────────────────────────────────────────────────

def train_models(parquet: str, symbols: list[str], lgb_params: dict,
                 train_days: int = TRAIN_DAYS) -> tuple:
    """
    Train entry + exit models on the most recent `train_days` of parquet data.
    Returns (entry_model, exit_model).
    """
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=train_days)
    val_cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)

    needed = (FEATURE_COLS_ALL
              + [ENTRY_LABEL_COL, EXIT_LABEL_COL, "timestamp", "symbol", "close"])
    needed = list(dict.fromkeys(needed))

    print(f"  Loading parquet from {cutoff.date()} onward...")
    df = pd.read_parquet(parquet, columns=needed, filters=[
        ("timestamp", ">=", cutoff)
    ])
    df = df[df["symbol"].isin(symbols)]
    if len(df) == 0:
        raise RuntimeError("No training data found in parquet for the given symbols/cutoff.")

    train_df = df[df["timestamp"] < val_cutoff].copy()
    val_df   = df[df["timestamp"] >= val_cutoff].copy()

    # ── Entry model ──────────────────────────────────────────────────────────
    # Train on ALL bars: NaN labels → 0 (avoid). Forces the model to be
    # selective — only fire on bars that look like confirmed swing bottoms.
    entry_tr  = train_df.copy(); entry_tr[ENTRY_LABEL_COL]  = entry_tr[ENTRY_LABEL_COL].fillna(0.0)
    entry_val = val_df.copy();   entry_val[ENTRY_LABEL_COL] = entry_val[ENTRY_LABEL_COL].fillna(0.0)

    X_tr  = np.nan_to_num(entry_tr[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr  = entry_tr[ENTRY_LABEL_COL].values.astype(int)
    X_val = np.nan_to_num(entry_val[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_val = entry_val[ENTRY_LABEL_COL].values.astype(int)

    pos_rate = y_tr.mean()
    scale_pw = (1 - pos_rate) / (pos_rate + 1e-9)

    print(f"  Training entry model: {len(X_tr):,} rows (pos_rate={pos_rate:.3f})")
    entry_model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        entry_model.fit(X_tr, y_tr,
                        eval_set=[(X_val, y_val)],
                        callbacks=[lgb.log_evaluation(-1),
                                   lgb.early_stopping(20, verbose=False)])

    # ── Score training set to build exit training data ───────────────────────
    # Score ALL bars (not just labeled) so exit training data matches live behavior.
    X_all = np.nan_to_num(df[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    df = df.copy()
    df["entry_proba"] = entry_model.predict_proba(X_all)[:, 1]

    # ── Build exit training rows ─────────────────────────────────────────────
    exit_rows = []
    rng = np.random.default_rng(42)
    for symbol, mkt in df.groupby("symbol", sort=False, observed=True):
        mkt   = mkt.sort_values("timestamp").reset_index(drop=True)
        n     = len(mkt)
        ep    = mkt["entry_proba"].to_numpy(dtype=np.float64)
        close = mkt["close"].to_numpy(dtype=np.float64)
        feats = mkt[FEATURE_COLS_ALL].values.astype(np.float32)
        xlbls = mkt[EXIT_LABEL_COL].to_numpy(dtype=np.float64)
        in_pos = -1

        for i in range(n):
            if i <= in_pos or np.isnan(ep[i]) or ep[i] < ENTRY_THRESHOLD:
                continue
            entry_close    = close[i]
            max_pnl_so_far = 0.0
            end = min(i + MAX_HORIZON + 1, n)
            labeled, hold = [], []

            for j in range(i + 1, end):
                pnl_j = float(np.log(close[j] / entry_close))
                max_pnl_so_far = max(max_pnl_so_far, pnl_j)
                row = (*feats[j], float(j - i), pnl_j, max_pnl_so_far)
                lbl = xlbls[j]
                if np.isnan(lbl):
                    hold.append((*row, 0.0))
                else:
                    labeled.append((*row, lbl))

            n_hold = min(len(hold), len(labeled) * HOLD_SAMPLE_RATIO)
            if n_hold > 0 and len(hold) > 0:
                idx = rng.choice(len(hold), size=n_hold, replace=False)
                hold = [hold[k] for k in idx]

            exit_rows.extend(labeled)
            exit_rows.extend(hold)
            in_pos = min(i + MAX_HORIZON, n - 1)

    if len(exit_rows) < 50:
        raise RuntimeError(f"Only {len(exit_rows)} exit training rows — not enough to train.")

    ea = np.array(exit_rows, dtype=np.float32)
    X_exit = np.nan_to_num(ea[:, :-1], nan=0.0)
    y_exit = ea[:, -1].astype(int)

    val_size = max(50, int(len(X_exit) * 0.1))
    val_idx  = rng.choice(len(X_exit), size=val_size, replace=False)
    tr_mask  = np.ones(len(X_exit), dtype=bool)
    tr_mask[val_idx] = False
    X_ev, y_ev = X_exit[val_idx], y_exit[val_idx]
    X_exit, y_exit = X_exit[tr_mask], y_exit[tr_mask]

    ep_rate   = y_exit.mean()
    exit_spw  = (1 - ep_rate) / (ep_rate + 1e-9)

    print(f"  Training exit  model: {len(X_exit):,} rows (pos_rate={ep_rate:.3f})")
    exit_model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=exit_spw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exit_model.fit(X_exit, y_exit,
                       eval_set=[(X_ev, y_ev)],
                       callbacks=[lgb.log_evaluation(-1),
                                  lgb.early_stopping(20, verbose=False)])

    print("  Models trained.")
    return entry_model, exit_model


# ── State persistence ─────────────────────────────────────────────────────────

def load_state() -> dict:
    """Load state from JSON. Returns empty state if file missing."""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"open_positions": {}, "last_retrain": None}


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ── Trade logging ─────────────────────────────────────────────────────────────

def log_trade(row: dict):
    df = pd.DataFrame([row])
    header = not TRADES_FILE.exists()
    df.to_csv(TRADES_FILE, mode="a", index=False, header=header)


# ── Bar timing ────────────────────────────────────────────────────────────────

def seconds_until_next_bar() -> float:
    """Seconds until the next 1-min bar close (next :XX+1:00 mark), plus a small buffer."""
    now = datetime.now(timezone.utc)
    target = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    delta = (target - now).total_seconds()
    return max(delta, 0)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(exit_threshold: float, dry_run: bool):
    print(f"Paper trader starting  |  exit_threshold={exit_threshold}  dry_run={dry_run}")

    # ── Load config ──────────────────────────────────────────────────────────
    parquet = config.PARQUET
    top_n   = config.TOP_N_MARKETS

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

    # ── Pick symbols ─────────────────────────────────────────────────────────
    print(f"Reading symbol list from {parquet}...")
    ts = pd.read_parquet(parquet, columns=["symbol", "timestamp"])
    ts = ts[ts["timestamp"] >= config.CUTOFF]
    if top_n:
        symbols = (ts.groupby("symbol").size()
                     .sort_values(ascending=False)
                     .head(top_n).index.tolist())
        print(f"Using top {top_n} symbols ({ts['symbol'].nunique()} total in parquet)")
    else:
        symbols = ts["symbol"].unique().tolist()
    del ts

    # ── Initial training ─────────────────────────────────────────────────────
    state = load_state()
    print("\nTraining models on recent parquet data...")
    entry_model, exit_model = train_models(parquet, symbols, lgb_params)
    last_retrain = datetime.now(timezone.utc)
    state["last_retrain"] = last_retrain.isoformat()
    save_state(state)

    fee_log = 2 * np.log(1 + FEE_PCT)

    print(f"\nOpen positions loaded: {list(state['open_positions'].keys()) or 'none'}")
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

        # ── Retrain check ────────────────────────────────────────────────────
        if (bar_time - last_retrain).days >= RETRAIN_DAYS:
            print("Retraining models...")
            try:
                entry_model, exit_model = train_models(parquet, symbols, lgb_params)
                last_retrain = bar_time
                state["last_retrain"] = last_retrain.isoformat()
                save_state(state)
            except Exception as e:
                print(f"  Retrain failed: {e} — continuing with existing models")

        # ── Scan all symbols ─────────────────────────────────────────────────
        open_pos = state["open_positions"]
        n_entry  = 0
        n_exit   = 0

        for symbol in symbols:
            time.sleep(1.0)  # respect 1 req/s Kraken rate limit

            ohlc = fetch_ohlc(symbol)
            if ohlc is None or len(ohlc) < 60:
                continue

            ticker = fetch_ticker_bid_ask(symbol)
            if ticker is not None:
                bid_price, ask_price = ticker
                mid = (bid_price + ask_price) / 2
                spread = (ask_price - bid_price) / mid if mid > 0 else None
            else:
                bid_price = ask_price = spread = None

            feat_series, close_price = compute_features(ohlc, spread=spread)
            if feat_series is None:
                continue

            feat_vec = np.nan_to_num(
                feat_series[FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0
            ).reshape(1, -1)

            # ── Log bar data for post-hoc comparison ─────────────────────────
            last_bar = ohlc.iloc[-2]  # last closed bar
            bar_row  = {
                "bar_time": bar_time.isoformat(),
                "symbol":   symbol,
                "open":     last_bar["open"],
                "high":     last_bar["high"],
                "low":      last_bar["low"],
                "close":    last_bar["close"],
                "volume":   last_bar["volume"],
                **{col: float(feat_series[col]) for col in FEATURE_COLS_ALL
                   if col in feat_series.index},
            }
            bar_df = pd.DataFrame([bar_row])
            bar_df.to_csv(BAR_LOG_FILE, mode="a", index=False,
                          header=not BAR_LOG_FILE.exists())

            # ── Exit check (if in position) ───────────────────────────────────
            if symbol in open_pos:
                pos = open_pos[symbol]
                bars_since = pos.get("bars_since", 1)
                pnl_since  = np.log(close_price / pos["entry_price"])
                max_pnl    = max(pos.get("max_pnl", 0.0), pnl_since)

                pos_feats  = np.array([[bars_since, pnl_since, max_pnl]], dtype=np.float32)
                exit_feats = np.hstack([feat_vec, pos_feats])

                exit_proba = exit_model.predict_proba(exit_feats)[0, 1]
                if bars_since <= 3:
                    print(f"    [debug] {symbol} bars_since={bars_since} pnl={pnl_since:.4f} exit_proba={exit_proba:.3f}")
                forced_exit = bars_since >= MAX_HORIZON

                if (exit_proba >= exit_threshold and bars_since >= MIN_HOLD_BARS) or forced_exit:
                    reason = "forced (max_horizon)" if forced_exit else f"exit_proba={exit_proba:.3f}"
                    fill_price = bid_price if bid_price is not None else close_price

                    gross  = np.log(fill_price / pos["entry_price"])
                    net    = gross - fee_log
                    pct    = (np.expm1(net)) * 100

                    trade = {
                        "symbol":       symbol,
                        "side":         "exit",
                        "bar_time":     bar_time.isoformat(),
                        "price":        fill_price,
                        "entry_price":  pos["entry_price"],
                        "gross_pct":    round(np.expm1(gross) * 100, 4),
                        "net_pct":      round(pct, 4),
                        "bars_held":    bars_since,
                        "reason":       reason,
                        "dry_run":      dry_run,
                    }
                    log_trade(trade)
                    del open_pos[symbol]
                    save_state(state)
                    n_exit += 1
                    sign = "+" if pct >= 0 else ""
                    print(f"  EXIT  {symbol:15s}  {sign}{pct:.3f}%  ({bars_since} bars)  [{reason}]")
                else:
                    # Update position tracking
                    pos["bars_since"] = bars_since + 1
                    pos["max_pnl"]    = max_pnl

                continue  # already in position — skip entry check

            # ── Entry check ───────────────────────────────────────────────────
            entry_proba = entry_model.predict_proba(feat_vec)[0, 1]

            if entry_proba >= ENTRY_THRESHOLD:
                fill_price = ask_price if ask_price is not None else close_price

                open_pos[symbol] = {
                    "entry_price": fill_price,
                    "entry_time":  bar_time.isoformat(),
                    "bars_since":  1,
                    "max_pnl":     0.0,
                }
                log_trade({
                    "symbol":    symbol,
                    "side":      "entry",
                    "bar_time":  bar_time.isoformat(),
                    "price":     fill_price,
                    "entry_proba": round(float(entry_proba), 4),
                    "dry_run":   dry_run,
                })
                save_state(state)
                n_entry += 1
                print(f"  ENTRY {symbol:15s}  @ {fill_price:.6g}  (proba={entry_proba:.3f})")

        state["open_positions"] = open_pos
        save_state(state)

        # ── Running PnL from trades file ──────────────────────────────────────
        try:
            tdf = pd.read_csv(TRADES_FILE, header=None, on_bad_lines="skip",
                              names=["symbol","side","bar_time","price","col4","col5",
                                     "net_pct","bars_held","reason","dry_run"])
            exits_df = tdf[tdf["side"] == "exit"].copy()
            exits_df["net_pct"] = pd.to_numeric(exits_df["net_pct"], errors="coerce")
            pnl = exits_df["net_pct"].dropna().values
            if len(pnl):
                wr            = (pnl > 0).mean()
                n_sym         = len(symbols)
                portfolio_est = pnl.sum() / n_sym
                print(f"  Entries: {n_entry}  Exits: {n_exit}  Open: {len(open_pos)}"
                      f"  |  closed={len(pnl)}  WR={wr:.0%}"
                      f"  mean={pnl.mean():+.3f}%"
                      f"  portfolio_est={portfolio_est:+.2f}%"
                      f"  (sum={pnl.sum():+.2f}% / {n_sym} markets)")
            else:
                print(f"  Entries: {n_entry}  Exits: {n_exit}  Open: {len(open_pos)}")
        except Exception:
            print(f"  Entries: {n_entry}  Exits: {n_exit}  Open: {len(open_pos)}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exit-threshold", type=float, default=0.65,
                        help="Exit model probability threshold (default 0.65)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Score signals but don't write any trades")
    args = parser.parse_args()

    try:
        run(exit_threshold=args.exit_threshold, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("\nStopped.")
