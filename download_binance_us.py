"""
Download 1-minute OHLCV klines from Binance US for all active USDT pairs.

Saves one CSV per symbol to DATA_DIR. Checkpointed — safe to interrupt
and resume; existing files are extended from where they left off.

Usage:
    python download_binance_us.py
    python download_binance_us.py --start-date 2024-07-01
    python download_binance_us.py --symbols BTCUSDT ETHUSDT SOLUSDT
"""

import os
import time
import argparse
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta
from tqdm import tqdm

BASE_URL = "https://api.binance.us"
DATA_DIR = "/home/severin/BinanceUS1m"
INTERVAL = "1m"
LIMIT    = 1000          # max candles per request (Binance limit)
REQ_WEIGHT = 2           # weight per klines request at limit=1000
MAX_WEIGHT  = 1200       # Binance US weight limit per minute
SAFE_WEIGHT = 500        # conservative — leaves headroom
SLEEP = 60.0 / (SAFE_WEIGHT / REQ_WEIGHT)   # seconds between requests (~0.24s)

# Stablecoins and wrapped tokens to skip
SKIP_SYMS = {
    "USDCUSDT", "DAIUSDT", "BUSDUSDT", "TUSDUSDT", "USDPUSDT",
    "WBTCUSDT", "WETHUSDT", "PAXUSDT", "HUSDUSDT", "SUSDT",
}
# Leveraged token name fragments to skip
SKIP_FRAGMENTS = {"UP", "DOWN", "BULL", "BEAR", "3L", "3S"}


def get_usdt_symbols() -> list[str]:
    resp = requests.get(f"{BASE_URL}/api/v3/exchangeInfo", timeout=30)
    resp.raise_for_status()
    syms = []
    for s in resp.json()["symbols"]:
        if s["quoteAsset"] != "USDT" or s["status"] != "TRADING":
            continue
        base = s["baseAsset"]
        if s["symbol"] in SKIP_SYMS:
            continue
        if any(frag in base for frag in SKIP_FRAGMENTS):
            continue
        syms.append(s["symbol"])
    return sorted(syms)


def fetch_klines(symbol: str, start_ms: int, end_ms: int) -> list:
    """Fetch all 1m klines between start_ms and end_ms (epoch ms)."""
    rows = []
    current = start_ms
    while current < end_ms:
        resp = requests.get(
            f"{BASE_URL}/api/v3/klines",
            params={"symbol": symbol, "interval": INTERVAL,
                    "startTime": current, "endTime": end_ms, "limit": LIMIT},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        current = batch[-1][0] + 60_000   # advance past last candle
        time.sleep(SLEEP)
    return rows


def rows_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count",
        "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ])
    df = df[["open_time", "open", "high", "low", "close",
             "volume", "count", "taker_buy_volume"]].copy()
    for col in ["open", "high", "low", "close", "volume", "taker_buy_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    df = df.drop(columns=["open_time"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default=None,
                        help="Start date YYYY-MM-DD (default: 8 months ago)")
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="Specific symbols to download (default: all USDT pairs)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    if args.start_date:
        start_dt = datetime.fromisoformat(args.start_date).replace(tzinfo=timezone.utc)
    else:
        start_dt = datetime.now(timezone.utc) - timedelta(days=240)  # ~8 months

    end_ms   = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int(start_dt.timestamp() * 1000)

    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        print("Fetching symbol list from Binance US...")
        symbols = get_usdt_symbols()

    print(f"Symbols : {len(symbols)}")
    print(f"From    : {start_dt.date()}")
    print(f"Data dir: {DATA_DIR}\n")

    for sym in tqdm(symbols, desc="Downloading"):
        path = os.path.join(DATA_DIR, f"{sym}.csv")

        # Checkpoint: resume from last row if file exists
        sym_start_ms = start_ms
        existing_df  = None
        if os.path.exists(path):
            try:
                existing_df = pd.read_csv(path, parse_dates=["timestamp"])
                last_ts = existing_df["timestamp"].max()
                resume_ms = int(last_ts.timestamp() * 1000) + 60_000
                if resume_ms >= end_ms - 120_000:
                    tqdm.write(f"  {sym}: up to date")
                    continue
                sym_start_ms = resume_ms
                tqdm.write(f"  {sym}: resuming from {last_ts}")
            except Exception:
                existing_df = None

        try:
            rows = fetch_klines(sym, sym_start_ms, end_ms)
            if not rows:
                tqdm.write(f"  {sym}: no data returned")
                continue

            new_df = rows_to_df(rows)

            if existing_df is not None:
                combined = pd.concat([existing_df, new_df], ignore_index=True)
                combined = combined.drop_duplicates("timestamp").sort_values("timestamp")
                combined.to_csv(path, index=False)
            else:
                new_df.to_csv(path, index=False)

        except requests.HTTPError as e:
            tqdm.write(f"  {sym}: HTTP {e.response.status_code} — skipping")
        except Exception as e:
            tqdm.write(f"  {sym}: error — {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
