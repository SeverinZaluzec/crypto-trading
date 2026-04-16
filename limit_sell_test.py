"""
Limit sell fill rate test.

For each symbol with no active position, each bar:
  1. Fetch ticker → get bid, ask, spread
  2. Place a market buy ($POSITION_USD) — guaranteed fill
  3. Next bar: confirm buy fill from history, place 4 limit sell orders via CLI
     at spread multiples above fill price (1×, 2×, 3×, 4× spread)
  4. Each bar: check open_orders + history to detect fills or cancels
     Cancel via CLI after HORIZON bars if not filled.

Logs every resolved order to limit_sell_test.csv.

Goal: measure real limit sell fill rate per spread-multiple TP level,
validating the touch_tp assumption in the backtest simulator.

Usage:
    python limit_sell_test.py --symbols-file data/fill_test_symbols.txt
    python limit_sell_test.py --symbols JUNOUSD SBRUSD --horizon 30
"""

import os, sys, json, time, argparse, csv, subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

# ── Kraken CLI location ────────────────────────────────────────────────────────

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
    return "kraken"

KRAKEN_CLI      = _find_kraken_cli()
KRAKEN_BASE     = "https://api.kraken.com/0/public"
REQUEST_TIMEOUT = 10
API_DELAY       = 0.34
LOG_FILE        = Path(__file__).parent / "limit_sell_test.csv"
STATE_FILE      = Path(__file__).parent / "limit_sell_test_state.json"

DEFAULT_SYMBOLS = None
DEFAULT_HORIZON = 30
POSITION_USD    = 10.0

TP_SPREAD_MULTIPLES = [
    ("tp_1x",  1.0),
    ("tp_2x",  2.0),
    ("tp_3x",  3.0),
    ("tp_4x",  4.0),
    ("tp_8x",  8.0),
    ("tp_16x", 16.0),
    ("tp_32x", 32.0),
]

LOG_COLS = [
    "bar_time", "symbol", "tp_label", "spread_frac",
    "tp_frac", "entry_price", "limit_sell_price", "order_id",
    "outcome", "bars_waited", "fill_price",
]


# ── Kraken helpers ─────────────────────────────────────────────────────────────

def _cli(*args):
    try:
        r = subprocess.run(
            [KRAKEN_CLI] + list(args) + ["--output", "json"],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode != 0:
            print(f"  [CLI error] {' '.join(str(a) for a in args)}: {r.stderr.strip()[:120]}")
            return None
        if not r.stdout.strip():
            print(f"  [CLI empty] {' '.join(str(a) for a in args)}")
            return None
        return json.loads(r.stdout)
    except FileNotFoundError:
        print(f"  [CLI not found] {KRAKEN_CLI}")
        return None
    except Exception as e:
        print(f"  [CLI exception] {e}")
        return None


def get_ticker(symbol: str):
    """Return (bid, ask, spread_frac) or None."""
    try:
        r = requests.get(f"{KRAKEN_BASE}/Ticker", params={"pair": symbol},
                         timeout=REQUEST_TIMEOUT)
        d = r.json()
        if d.get("error"):
            return None
        key  = list(d["result"].keys())[0]
        bid  = float(d["result"][key]["b"][0])
        ask  = float(d["result"][key]["a"][0])
        mid  = (bid + ask) / 2
        if mid <= 0:
            return None
        return bid, ask, (ask - bid) / mid
    except Exception:
        return None


def place_market_buy(symbol, volume):
    r = _cli("paper", "buy", symbol, f"{volume:.8f}", "--type", "market")
    if r and "order_id" in r:
        return r["order_id"]
    return None


def place_limit_sell(symbol, volume, price):
    r = _cli("paper", "sell", symbol, f"{volume:.8f}",
             "--type", "limit", "--price", f"{price:.6g}")
    if r and "order_id" in r:
        return r["order_id"]
    return None


def cancel_order(oid):
    try:
        subprocess.run([KRAKEN_CLI, "paper", "cancel", oid, "--yes"],
                       capture_output=True, text=True, timeout=20)
        return True
    except subprocess.TimeoutExpired:
        return False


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


def log_row(row: dict):
    header = not LOG_FILE.exists()
    with open(LOG_FILE, "a") as f:
        if header:
            f.write(",".join(LOG_COLS) + "\n")
        f.write(",".join(str(row.get(c, "")) for c in LOG_COLS) + "\n")


def load_state():
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"buying": {}, "positions": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def print_summary():
    if not LOG_FILE.exists():
        return
    rows     = list(csv.DictReader(open(LOG_FILE)))
    resolved = [r for r in rows if r["outcome"] in ("filled", "cancelled")]
    if not resolved:
        return
    total_fills = sum(1 for r in resolved if r["outcome"] == "filled")
    print(f"\n  Cumulative: {len(resolved)} resolved  "
          f"fill_rate={total_fills/len(resolved):.1%}  "
          f"({total_fills} filled / {len(resolved)-total_fills} cancelled)")
    for label, _ in TP_SPREAD_MULTIPLES:
        sub = [r for r in resolved if r["tp_label"] == label]
        if not sub:
            continue
        fills    = sum(1 for r in sub if r["outcome"] == "filled")
        rate     = fills / len(sub)
        tp_fracs = [float(r["tp_frac"]) for r in sub if r["tp_frac"]]
        med_pct  = (sum(tp_fracs) / len(tp_fracs) * 100) if tp_fracs else 0
        print(f"    {label} (avg {med_pct:.3f}%): {rate:.1%}  ({fills}/{len(sub)})")


# ── Main ───────────────────────────────────────────────────────────────────────

def run(symbols, horizon):
    print("Limit sell fill rate test  (CLI order tracking, spread-multiple TP)")
    print(f"  CLI        : {KRAKEN_CLI}")
    print(f"  Symbols    : {len(symbols)}")
    print(f"  Horizon    : {horizon} bars")
    print(f"  TP multiples: {[l for l, _ in TP_SPREAD_MULTIPLES]} × spread")
    print(f"  Log        : {LOG_FILE}\n")

    bal = _cli("paper", "balance")
    if bal is None:
        print("ERROR: kraken CLI not working")
        sys.exit(1)
    usd = bal.get("balances", {}).get("USD", {}).get("available", 0)
    print(f"  Paper USD: ${usd:,.2f}\n")
    print("Waiting for next bar...\n")

    state = load_state()

    while True:
        wait = seconds_until_next_bar()
        print(f"  Sleeping {wait:.0f}s...", flush=True)
        time.sleep(wait)

        bar_time      = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M UTC")
        open_ids      = get_open_order_ids()
        filled_trades = get_filled_trades()

        n_filled = n_cancelled = n_bought = n_sells_placed = 0

        # ── 1. Confirm pending market buys → place limit sells ─────────────────
        for sym in list(state["buying"].keys()):
            b   = state["buying"][sym]
            oid = b["order_id"]

            if oid in filled_trades:
                fill_price  = float(filled_trades[oid].get("price", b["ask_at_order"]))
                spread_frac = b["spread_frac"]
                volume_per  = b["volume"] / len(TP_SPREAD_MULTIPLES)

                sells = {}
                for tp_label, mult in TP_SPREAD_MULTIPLES:
                    tp_frac     = spread_frac * mult
                    limit_price = fill_price * (1 + tp_frac)
                    time.sleep(API_DELAY)
                    sell_oid = place_limit_sell(sym, volume_per, limit_price)
                    if sell_oid:
                        sells[tp_label] = {
                            "order_id":         sell_oid,
                            "tp_frac":          round(tp_frac, 8),
                            "spread_frac":      round(spread_frac, 8),
                            "entry_price":      round(fill_price, 10),
                            "limit_sell_price": round(limit_price, 10),
                            "bars_waited":      0,
                        }
                        n_sells_placed += 1
                        print(f"  SELL_PLACED {sym:12s}  {tp_label} ({mult}×spread)  "
                              f"entry={fill_price:.6g}  limit={limit_price:.6g}  "
                              f"spread={spread_frac*100:.3f}%")
                    else:
                        print(f"  [warn] sell placement failed {sym} {tp_label}")

                if sells:
                    state["positions"][sym] = {"sells": sells}
                del state["buying"][sym]
                save_state(state)
            else:
                print(f"  BUY_PENDING {sym:12s}  waiting for fill confirmation")

        # ── 2. Check pending limit sells via CLI ───────────────────────────────
        for sym in list(state["positions"].keys()):
            sells = state["positions"][sym]["sells"]

            for tp_label in list(sells.keys()):
                s   = sells[tp_label]
                oid = s["order_id"]

                if oid not in open_ids:
                    if oid in filled_trades:
                        fill_price = float(filled_trades[oid].get("price",
                                                                   s["limit_sell_price"]))
                        print(f"  FILLED   {sym:12s}  {tp_label}  "
                              f"limit={s['limit_sell_price']:.6g}  "
                              f"fill={fill_price:.6g}  ({s['bars_waited']+1} bars)")
                        log_row({
                            "bar_time":         bar_time,
                            "symbol":           sym,
                            "tp_label":         tp_label,
                            "spread_frac":      s["spread_frac"],
                            "tp_frac":          s["tp_frac"],
                            "entry_price":      s["entry_price"],
                            "limit_sell_price": s["limit_sell_price"],
                            "order_id":         oid,
                            "outcome":          "filled",
                            "bars_waited":      s["bars_waited"] + 1,
                            "fill_price":       fill_price,
                        })
                        n_filled += 1
                    else:
                        # Gone from open orders but not in history — unexpected
                        print(f"  EXPIRED  {sym:12s}  {tp_label}  (gone, not in fills)")
                        log_row({
                            "bar_time":         bar_time,
                            "symbol":           sym,
                            "tp_label":         tp_label,
                            "spread_frac":      s["spread_frac"],
                            "tp_frac":          s["tp_frac"],
                            "entry_price":      s["entry_price"],
                            "limit_sell_price": s["limit_sell_price"],
                            "order_id":         oid,
                            "outcome":          "expired",
                            "bars_waited":      s["bars_waited"] + 1,
                            "fill_price":       "",
                        })
                    del sells[tp_label]

                elif s["bars_waited"] >= horizon:
                    ok = cancel_order(oid)
                    if ok:
                        print(f"  CANCEL   {sym:12s}  {tp_label}  "
                              f"(no fill after {horizon} bars)  "
                              f"limit={s['limit_sell_price']:.6g}")
                        log_row({
                            "bar_time":         bar_time,
                            "symbol":           sym,
                            "tp_label":         tp_label,
                            "spread_frac":      s["spread_frac"],
                            "tp_frac":          s["tp_frac"],
                            "entry_price":      s["entry_price"],
                            "limit_sell_price": s["limit_sell_price"],
                            "order_id":         oid,
                            "outcome":          "cancelled",
                            "bars_waited":      s["bars_waited"],
                            "fill_price":       "",
                        })
                        n_cancelled += 1
                        del sells[tp_label]
                    else:
                        print(f"  [warn] cancel timed out {sym} {tp_label} — retry next bar")
                        s["bars_waited"] += 1
                else:
                    s["bars_waited"] += 1
                    print(f"  WAITING  {sym:12s}  {tp_label}  "
                          f"bar {s['bars_waited']}/{horizon}  "
                          f"limit={s['limit_sell_price']:.6g}")

            if not sells:
                del state["positions"][sym]

        save_state(state)

        # ── 3. Place new market buys for idle symbols ──────────────────────────
        active_syms = set(state["buying"]) | set(state["positions"])
        for sym in symbols:
            if sym in active_syms:
                continue

            time.sleep(API_DELAY)
            ticker = get_ticker(sym)
            if ticker is None:
                continue
            bid, ask, spread_frac = ticker
            volume = POSITION_USD / ask
            if volume <= 0:
                continue

            oid = place_market_buy(sym, volume)
            if oid:
                state["buying"][sym] = {
                    "order_id":     oid,
                    "ask_at_order": round(ask, 10),
                    "spread_frac":  round(spread_frac, 8),
                    "volume":       round(volume, 8),
                }
                save_state(state)
                n_bought += 1
                print(f"  BUY      {sym:12s}  ask={ask:.6g}  "
                      f"spread={spread_frac*100:.3f}%  vol={volume:.6g}")

        # ── Bar summary ────────────────────────────────────────────────────────
        n_pending = sum(len(p["sells"]) for p in state["positions"].values())
        print(f"\n  {bar_time}  bought={n_bought}  "
              f"sells_placed={n_sells_placed}  filled={n_filled}  "
              f"cancelled={n_cancelled}  pending={n_pending}")
        print_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols",      nargs="+", default=None)
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--horizon",      type=int, default=DEFAULT_HORIZON)
    args = parser.parse_args()

    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [l.strip() for l in f if l.strip()]
        print(f"Symbols from file: {len(syms)}")
    elif args.symbols:
        syms = args.symbols
    else:
        print("ERROR: provide --symbols or --symbols-file")
        sys.exit(1)

    try:
        run(syms, args.horizon)
    except KeyboardInterrupt:
        print("\nStopped.")
