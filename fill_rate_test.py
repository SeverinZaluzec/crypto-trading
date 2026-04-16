"""
Fill rate test — places a limit order at mid price every bar on selected symbols,
cancels after FILL_BARS if unfilled, logs outcomes.

Goal: measure real fill rate vs the theoretical 36.5% from the backtest simulator.

Usage:
    python fill_rate_test.py
    python fill_rate_test.py --symbols JUNOUSD SBRUSD LITUSD --fill-bars 3
    python fill_rate_test.py --dip-pct 0.002  # limit offset below mid
"""

import os, sys, json, time, argparse, subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

# Locate kraken CLI cross-platform
def _find_kraken_cli() -> str:
    if sys.platform == "win32":
        candidates = [
            Path.home() / ".cargo" / "bin" / "kraken.exe",
            Path("C:/Users") / os.environ.get("USERNAME", "") / ".cargo" / "bin" / "kraken.exe",
        ]
    else:
        candidates = [
            Path.home() / ".cargo" / "bin" / "kraken",
            Path("/usr/local/bin/kraken"),
        ]
    for p in candidates:
        if p.exists():
            return str(p)
    return "kraken"   # hope it's in PATH

KRAKEN_CLI      = _find_kraken_cli()
KRAKEN_BASE     = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 10
API_DELAY       = 0.34
LOG_FILE        = Path(__file__).parent / "fill_rate_test.csv"
STATE_FILE      = Path(__file__).parent / "fill_rate_test_state.json"

# Defaults
DEFAULT_SYMBOLS  = ["JUNOUSD", "SBRUSD", "LITUSD", "MNGOUSD", "MIRUSD"]
DEFAULT_FILL_BARS = 3
DEFAULT_DIP_PCT   = None    # None = use spread/2 per symbol (matches simulator)
POSITION_USD      = 10.0    # tiny size — just testing fills


# ── Kraken helpers ─────────────────────────────────────────────────────────────

def _cli(*args):
    try:
        r = subprocess.run(
            [KRAKEN_CLI] + list(args) + ["--output", "json"],
            capture_output=True, text=True, timeout=15
        )
        if r.returncode != 0:
            print(f"  [CLI error] {' '.join(str(a) for a in args)}: {r.stderr.strip()[:120]}")
            return None
        if not r.stdout.strip():
            print(f"  [CLI empty] {' '.join(str(a) for a in args)}")
            return None
        return json.loads(r.stdout)
    except FileNotFoundError:
        print(f"  [CLI not found] {KRAKEN_CLI} — check installation")
        return None
    except Exception as e:
        print(f"  [CLI exception] {e}")
        return None


def get_mid(symbol: str):
    """Return (bid, ask, mid) or None."""
    try:
        r = requests.get(f"{KRAKEN_BASE}/Ticker", params={"pair": symbol},
                         timeout=REQUEST_TIMEOUT)
        d = r.json()
        if d.get("error"):
            return None
        key = list(d["result"].keys())[0]
        bid = float(d["result"][key]["b"][0])
        ask = float(d["result"][key]["a"][0])
        return bid, ask, (bid + ask) / 2
    except Exception:
        return None


def place_limit_buy(symbol, volume, price):
    r = _cli("paper", "buy", symbol, f"{volume:.8f}",
             "--type", "limit", "--price", f"{price:.10f}")
    if r and "order_id" in r:
        return r["order_id"]
    return None




def get_open_order_ids():
    r = _cli("paper", "orders")
    if r and "open_orders" in r:
        return {o["id"] for o in r["open_orders"]}
    return set()


def get_filled_trades():
    r = _cli("paper", "history")
    if not r or "trades" not in r:
        return {}
    return {(t.get("order_id") or t.get("id")): t for t in r["trades"]}


def seconds_until_next_bar():
    now    = datetime.now(timezone.utc)
    target = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    return max((target - now).total_seconds(), 0)


def log(row: dict):
    header = not LOG_FILE.exists()
    cols   = ["bar_time", "symbol", "order_id", "limit_price", "mid_price",
              "dip_pct", "spread_frac", "outcome", "bars_waited", "fill_price"]
    with open(LOG_FILE, "a") as f:
        if header:
            f.write(",".join(cols) + "\n")
        f.write(",".join(str(row.get(c, "")) for c in cols) + "\n")


def load_state():
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"pending": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ── Main ───────────────────────────────────────────────────────────────────────

def run(symbols, fill_bars, dip_pct):
    print(f"Fill rate test")
    print(f"  CLI       : {KRAKEN_CLI}")
    print(f"  Symbols   : {symbols}")
    print(f"  Fill bars : {fill_bars}")
    print(f"  Dip pct   : {'spread/2 per symbol' if dip_pct is None else f'{dip_pct*100:.2f}% below mid'}")
    print(f"  Log       : {LOG_FILE}")

    # Startup check
    bal = _cli("paper", "balance")
    if bal is None:
        print("  ERROR: kraken CLI not working — check path and installation")
        sys.exit(1)
    usd = bal.get("balances", {}).get("USD", {}).get("available", 0)
    print(f"  Paper USD : ${usd:,.2f}")
    print(f"\nWaiting for next bar...\n")

    state = load_state()

    while True:
        wait = seconds_until_next_bar()
        print(f"  Sleeping {wait:.0f}s...", flush=True)
        time.sleep(wait)

        bar_time     = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M UTC")
        open_ids     = get_open_order_ids()
        filled_trades = get_filled_trades()
        pending      = state["pending"]

        n_filled = n_expired = n_cancelled = 0

        # ── Check existing pending orders ─────────────────────────────────────
        for sym in list(pending.keys()):
            p = pending[sym]
            oid = p["order_id"]

            if oid not in open_ids:
                if oid in filled_trades:
                    fill_price = float(filled_trades[oid].get("price", p["limit_price"]))
                    print(f"  FILLED   {sym:12s}  limit={p['limit_price']:.6g}  "
                          f"fill={fill_price:.6g}  ({p['bars_waited']+1} bars)")
                    log({**p, "outcome": "filled", "bars_waited": p["bars_waited"]+1,
                         "fill_price": fill_price, "bar_time": bar_time})
                    n_filled += 1
                else:
                    print(f"  EXPIRED  {sym:12s}  (order gone, not in fills)")
                    log({**p, "outcome": "expired", "bars_waited": p["bars_waited"]+1,
                         "fill_price": "", "bar_time": bar_time})
                    n_expired += 1
                del pending[sym]
                continue

            p["bars_waited"] += 1
            if p["bars_waited"] >= fill_bars:
                try:
                    subprocess.run([KRAKEN_CLI, "paper", "cancel", oid, "--yes"],
                                   capture_output=True, text=True, timeout=20)
                    cancelled_ok = True
                except subprocess.TimeoutExpired:
                    print(f"  [warn] cancel timed out for {oid} — retrying next bar")
                    cancelled_ok = False

                if cancelled_ok:
                    print(f"  CANCEL   {sym:12s}  (no fill after {fill_bars} bars)  "
                          f"limit={p['limit_price']:.6g}")
                    log({**p, "outcome": "cancelled", "bars_waited": p["bars_waited"],
                         "fill_price": "", "bar_time": bar_time})
                    del pending[sym]
                    n_cancelled += 1
            else:
                print(f"  WAITING  {sym:12s}  bar {p['bars_waited']}/{fill_bars}")

        save_state(state)

        # ── Place new orders on symbols not currently pending ─────────────────
        n_posted = 0
        for sym in symbols:
            if sym in pending:
                continue

            time.sleep(API_DELAY)
            ticker = get_mid(sym)
            if ticker is None:
                continue
            bid, ask, mid = ticker
            spread_frac = (ask - bid) / mid if mid > 0 else 1.0
            # Use spread/2 as offset (matches simulator default) unless
            # caller overrides with explicit dip_pct
            offset      = dip_pct if dip_pct is not None else spread_frac / 2
            limit_price = mid * (1 - offset)
            volume      = POSITION_USD / limit_price if limit_price > 0 else 0
            if volume <= 0:
                continue

            oid = place_limit_buy(sym, volume, limit_price)
            if oid:
                pending[sym] = {
                    "symbol":      sym,
                    "order_id":    oid,
                    "limit_price": round(limit_price, 10),
                    "mid_price":   round(mid, 10),
                    "dip_pct":     round(offset, 6),
                    "spread_frac": round(spread_frac, 6),
                    "bars_waited": 0,
                }
                save_state(state)
                n_posted += 1
                print(f"  POSTED   {sym:12s}  mid={mid:.6g}  "
                      f"limit={limit_price:.6g}  spread={spread_frac:.4f}")

        # ── Bar summary ───────────────────────────────────────────────────────
        print(f"\n  {bar_time}  posted={n_posted}  filled={n_filled}  "
              f"cancelled={n_cancelled}  pending={len(pending)}")

        if LOG_FILE.exists():
            import csv
            rows = list(csv.DictReader(open(LOG_FILE)))
            resolved = [r for r in rows if r["outcome"] in ("filled", "cancelled")]
            if resolved:
                fills  = sum(1 for r in resolved if r["outcome"] == "filled")
                rate   = fills / len(resolved)
                print(f"  Cumulative: {len(resolved)} resolved  "
                      f"fill_rate={rate:.1%}  ({fills} filled / {len(resolved)-fills} cancelled)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols",      nargs="+", default=None)
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--fill-bars", type=int,   default=DEFAULT_FILL_BARS)
    parser.add_argument("--dip-pct",   type=float, default=DEFAULT_DIP_PCT,
                        help="Offset below mid as fraction. Default: spread/2 per symbol")
    args = parser.parse_args()

    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [l.strip() for l in f if l.strip()]
    elif args.symbols:
        syms = args.symbols
    else:
        syms = DEFAULT_SYMBOLS

    try:
        run(syms, args.fill_bars, args.dip_pct)
    except KeyboardInterrupt:
        print("\nStopped.")
