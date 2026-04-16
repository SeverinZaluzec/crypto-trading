#!/usr/bin/env python3
"""
Ticker logger — polls Kraken public Ticker endpoint for all symbols,
batched into chunks so all 150 coins cost ~3 requests per cycle.

Logs to CSV in append mode with immediate flush — safe to kill and restart
at any time without losing data or corrupting the file.

Usage:
    python ticker_logger.py
    python ticker_logger.py --interval 5 --out ticker_log.csv
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(__file__))
import config

# ── Config ─────────────────────────────────────────────────────────────────────

KRAKEN_BASE     = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 15
CHUNK_SIZE      = 50        # pairs per ticker request (well under URL limit)
DEFAULT_OUT     = Path(__file__).parent / "ticker_log.csv"
DEFAULT_INTERVAL = 5        # seconds between poll cycles

FIELDNAMES = ["timestamp", "symbol", "bid", "ask", "last", "volume_24h", "vwap_24h"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_symbols() -> list[str]:
    import pandas as pd
    syms = pd.read_parquet(config.PARQUET, columns=["symbol"])["symbol"].unique().tolist()
    return sorted(syms)[: config.TOP_N_MARKETS]


def fetch_ticker_chunk(pairs: list[str]) -> dict:
    """Fetch ticker for a list of pairs. Returns {symbol: row_dict}."""
    pair_str = ",".join(pairs)
    try:
        resp = requests.get(
            f"{KRAKEN_BASE}/Ticker",
            params={"pair": pair_str},
            timeout=REQUEST_TIMEOUT,
        )
        data = resp.json()
    except Exception as e:
        print(f"  [warn] ticker request failed: {e}")
        return {}

    if data.get("error"):
        errs = data["error"]
        # filter out Unknown Asset pair noise (delisted coins)
        real_errors = [e for e in errs if "Unknown asset pair" not in e]
        if real_errors:
            print(f"  [warn] Kraken errors: {real_errors}")
        return {}

    rows = {}
    for key, val in data.get("result", {}).items():
        # Kraken may return a different key than the requested pair name
        # map back by iterating requested pairs to find the match
        matched = next((p for p in pairs if p.upper() in key.upper() or key.upper() in p.upper()), key)
        try:
            rows[matched] = {
                "bid":        float(val["b"][0]),
                "ask":        float(val["a"][0]),
                "last":       float(val["c"][0]),
                "volume_24h": float(val["v"][1]),
                "vwap_24h":   float(val["p"][1]),
            }
        except (KeyError, IndexError, ValueError):
            pass
    return rows


def poll_all(symbols: list[str]) -> list[dict]:
    """Poll all symbols in chunks, return list of row dicts with timestamp."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    chunks = [symbols[i : i + CHUNK_SIZE] for i in range(0, len(symbols), CHUNK_SIZE)]
    for chunk in chunks:
        tick = fetch_ticker_chunk(chunk)
        for sym, vals in tick.items():
            rows.append({"timestamp": ts, "symbol": sym, **vals})
        # small gap between chunk requests to be polite
        if len(chunks) > 1:
            time.sleep(0.3)
    return rows


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                        help="Seconds between poll cycles (default 5)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Output CSV path (appended to on restart)")
    args = parser.parse_args()

    out_path: Path = args.out
    interval: float = args.interval

    print(f"Loading symbol list from parquet...")
    symbols = load_symbols()
    print(f"  {len(symbols)} symbols")
    print(f"Output : {out_path}")
    print(f"Interval: {interval}s   Chunk size: {CHUNK_SIZE}")
    print(f"Press Ctrl+C to stop.\n")

    # open in append mode — restart-safe
    write_header = not out_path.exists() or out_path.stat().st_size == 0
    f = open(out_path, "a", newline="", buffering=1)  # line-buffered
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if write_header:
        writer.writeheader()
        f.flush()

    cycle = 0
    try:
        while True:
            t0 = time.monotonic()
            rows = poll_all(symbols)
            elapsed = time.monotonic() - t0

            for row in rows:
                writer.writerow(row)
            f.flush()

            cycle += 1
            n = len(rows)
            ts_now = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(f"[{ts_now}]  cycle {cycle:>4}  {n:>3} symbols  fetch={elapsed:.1f}s")

            # sleep for whatever's left of the interval
            sleep_for = max(0.0, interval - elapsed)
            time.sleep(sleep_for)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        f.flush()
        f.close()
        print(f"Log saved to {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
