"""
Build per-bar order book depth features from the raw orderbook CSVs logged
by datalogger.py.

For each 1-min bar, finds the nearest book snapshot (within 90s), then computes:
  bid_vol_02pct   — total bid volume within 0.2% below mid
  ask_vol_02pct   — total ask volume within 0.2% above mid
  depth_imbalance — (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9)
  book_spread     — (best_ask - best_bid) / mid

Output: parquet at data/depth_features.parquet with columns:
  symbol, timestamp (1-min bar), bid_vol_02pct, ask_vol_02pct,
  depth_imbalance, book_spread

Usage:
    python build_depth_features.py
    python build_depth_features.py --symbols-file data/profitable_symbols.txt
    python build_depth_features.py --depth-pct 0.003
"""

import os, sys, argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
import config

KRAKEN1M_DIR = Path("/home/severin/Kraken1m")
DEPTH_PCT    = 0.002    # fraction of mid to include in depth window
MAX_SNAP_AGE = 90       # seconds — discard snapshots older than this vs bar time
OUTPUT       = Path(__file__).parent / "data" / "depth_features.parquet"


def aggregate_snapshot(bid_df: pd.DataFrame, ask_df: pd.DataFrame,
                       depth_pct: float) -> dict:
    """Compute depth features from one snapshot's bid/ask dataframes."""
    try:
        best_bid = float(bid_df["bid_price"].max())
        best_ask = float(ask_df["ask_price"].min())
    except Exception:
        return None

    if best_bid <= 0 or best_ask <= 0 or best_ask <= best_bid:
        return None

    mid         = (best_bid + best_ask) / 2
    bid_cutoff  = mid * (1 - depth_pct)
    ask_cutoff  = mid * (1 + depth_pct)
    book_spread = (best_ask - best_bid) / mid

    bid_vol = float(bid_df.loc[bid_df["bid_price"] >= bid_cutoff, "bid_volume"].sum())
    ask_vol = float(ask_df.loc[ask_df["ask_price"] <= ask_cutoff, "ask_volume"].sum())

    return {
        "bid_vol_02pct":    bid_vol,
        "ask_vol_02pct":    ask_vol,
        "depth_imbalance":  (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-9),
        "book_spread":      book_spread,
    }


def process_symbol(sym: str, depth_pct: float) -> pd.DataFrame | None:
    bid_path = KRAKEN1M_DIR / f"{sym}_orderbook_bid.csv"
    ask_path = KRAKEN1M_DIR / f"{sym}_orderbook_ask.csv"

    if not bid_path.exists() or not ask_path.exists():
        return None

    try:
        bid_raw = pd.read_csv(bid_path)
        ask_raw = pd.read_csv(ask_path)
    except Exception as e:
        print(f"  {sym}: read error — {e}")
        return None

    # Need poll_time column — old data won't have it
    if "poll_time" not in bid_raw.columns or "poll_time" not in ask_raw.columns:
        return None

    bid_raw["poll_time"] = pd.to_datetime(bid_raw["poll_time"])
    ask_raw["poll_time"] = pd.to_datetime(ask_raw["poll_time"])

    # Rename columns for consistency
    bid_raw = bid_raw.rename(columns={"price": "bid_price", "volume": "bid_volume"})
    ask_raw = ask_raw.rename(columns={"price": "ask_price", "volume": "ask_volume"})
    for col in ["bid_price", "bid_volume"]:
        bid_raw[col] = pd.to_numeric(bid_raw[col], errors="coerce")
    for col in ["ask_price", "ask_volume"]:
        ask_raw[col] = pd.to_numeric(ask_raw[col], errors="coerce")

    # Group by snapshot (poll_time)
    bid_snaps = {pt: grp for pt, grp in bid_raw.groupby("poll_time")}
    ask_snaps = {pt: grp for pt, grp in ask_raw.groupby("poll_time")}

    # Align: find common poll_times
    common_times = sorted(set(bid_snaps.keys()) & set(ask_snaps.keys()))
    if not common_times:
        return None

    snap_times = np.array([t.timestamp() for t in common_times])

    # Build 1-min bar grid covering the snapshot range
    t_min = common_times[0].floor("1min")
    t_max = common_times[-1].ceil("1min")
    bars  = pd.date_range(t_min, t_max, freq="1min")

    rows = []
    for bar in bars:
        bar_ts   = bar.timestamp()
        # Find nearest snapshot
        diffs    = np.abs(snap_times - bar_ts)
        nearest  = int(np.argmin(diffs))
        if diffs[nearest] > MAX_SNAP_AGE:
            continue

        pt    = common_times[nearest]
        feats = aggregate_snapshot(bid_snaps[pt], ask_snaps[pt], depth_pct)
        if feats is None:
            continue

        rows.append({"timestamp": bar, **feats})

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["symbol"] = sym
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--depth-pct",    type=float, default=DEPTH_PCT)
    parser.add_argument("--output",       default=str(OUTPUT))
    args = parser.parse_args()

    if args.symbols_file:
        with open(args.symbols_file) as f:
            symbols = [l.strip() for l in f if l.strip()]
    else:
        # All symbols that have orderbook files
        symbols = sorted({
            p.stem.replace("_orderbook_bid", "")
            for p in KRAKEN1M_DIR.glob("*_orderbook_bid.csv")
        })

    print(f"Processing {len(symbols)} symbols  (depth_pct={args.depth_pct*100:.1f}%)")

    all_dfs = []
    skipped = 0
    for sym in tqdm(symbols):
        df = process_symbol(sym, args.depth_pct)
        if df is None:
            skipped += 1
        else:
            all_dfs.append(df)

    if not all_dfs:
        print(f"No data found. Have you restarted datalogger.py with the poll_time fix?")
        sys.exit(1)

    out = pd.concat(all_dfs, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    for col in ["bid_vol_02pct", "ask_vol_02pct", "depth_imbalance", "book_spread"]:
        out[col] = out[col].astype(np.float32)

    out.to_parquet(args.output, index=False)
    print(f"\nDone. {len(out):,} bars across {len(all_dfs)} symbols")
    print(f"Skipped {skipped} symbols (no poll_time column — old data)")
    print(f"Output: {args.output}")
    print(out.describe())
