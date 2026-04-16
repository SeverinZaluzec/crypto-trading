"""
Cross-sectional momentum strategy backtest.

Each rebalance period:
  1. Rank all symbols by LOOKBACK-day return.
  2. Hold top N_POSITIONS symbols, equal weight.
  3. Pay taker fee on turnover (coins entering/leaving portfolio).

Uses Kraken quarterly daily (1440-min) OHLCV data.

Usage:
    python momentum_backtest.py                  # sweep all params
    python momentum_backtest.py --lookback 7 --n-positions 5 --rebal-days 3
    python momentum_backtest.py --capital 400 --fee-pct 0.0025  # maker fees
"""

import os
import argparse
import numpy as np
import pandas as pd
from itertools import product

DATA_DIR  = "/home/severin/Kraken_OHLCVT/master_q4"
FEE_PCT   = 0.004   # 0.40% taker per side (Kraken base tier)

SKIP_SYMS = {
    "USDCUSD", "USDTUSD", "DAIUSD", "USDSUSD", "USDGUSD", "USDQUSD",
    "PYUSDUSD", "TUSD", "TUSDUSD", "EURUSD", "GBPUSD", "AUDUSD",
    "EURTUSD", "EURQUSD", "PAXGUSD", "WBTCUSD", "TBTCUSD", "ETHWUSD",
    "WUSD", "ETHPYUSD",
}

# Established large-caps — known to still exist and be liquid
MAJOR_SYMS = {
    "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD", "ADAUSD", "DOTUSD",
    "LINKUSD", "LTCUSD", "AVAXUSD", "MATICUSD", "UNIUSD", "ATOMUSD",
    "XLMUSD", "ALGOUSD", "FILUSD", "AAVEUSD", "SNXUSD", "COMPUSD",
    "MKRUSD", "YFIUSD", "KSMUSD", "DASHUSD", "ZECUSD", "XMRUSD",
    "EOSUSD", "TRXUSD", "DOTUSD", "NEARUSD", "FTMUSD", "APTUSD",
}


def load_daily_prices(data_dir: str, major_only: bool = False) -> pd.DataFrame:
    """Load all USD daily close prices → wide DataFrame (date × symbol)."""
    files = [
        f for f in os.listdir(data_dir)
        if f.endswith("_1440.csv")
        and not f.endswith(":Zone.Identifier")
        and f.replace("_1440.csv", "").endswith("USD")
    ]

    frames = {}
    for fname in files:
        sym = fname.replace("_1440.csv", "")
        if sym in SKIP_SYMS:
            continue
        if major_only and sym not in MAJOR_SYMS:
            continue
        path = os.path.join(data_dir, fname)
        try:
            df = pd.read_csv(
                path, header=None,
                names=["timestamp", "open", "high", "low", "close", "volume", "count"],
                usecols=["timestamp", "close"],
            )
            df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
            df = df.sort_values("date").drop_duplicates("date")
            df = df[df["close"] > 0]
            if len(df) >= 90:   # need at least 90 days
                frames[sym] = df.set_index("date")["close"]
        except Exception:
            continue

    prices = pd.DataFrame(frames).sort_index()
    return prices


def run_backtest(
    prices: pd.DataFrame,
    lookback: int,
    n_positions: int,
    rebal_days: int,
    capital: float,
    fee_pct: float,
) -> dict:
    """Simulate momentum strategy. Returns performance metrics dict."""
    # Forward-fill intra-series gaps (no new coins introduced, just gaps)
    prices = prices.ffill()

    log_prices = np.log(prices)
    momentum   = log_prices - log_prices.shift(lookback)

    # Only start after enough warmup
    start_idx  = lookback + rebal_days
    all_dates  = prices.index
    if start_idx >= len(all_dates):
        return {"error": "not enough data"}

    rebal_dates = all_dates[start_idx::rebal_days]

    portfolio_value  = capital
    current_holdings: set = set()
    trade_log = []

    for i, date in enumerate(rebal_dates[:-1]):
        next_date = rebal_dates[i + 1]

        # Rank by lookback-day momentum; require valid data on this date
        day_mom   = momentum.loc[date].dropna()
        available = day_mom[prices.loc[date, day_mom.index].notna()]
        if len(available) < n_positions:
            continue

        top_n = set(available.nlargest(n_positions).index)

        # Fee only on coins that change (turnover)
        entering = top_n - current_holdings
        exiting  = current_holdings - top_n
        turnover_fraction = (len(entering) + len(exiting)) / n_positions
        fee_cost = turnover_fraction * fee_pct

        current_holdings = top_n

        # Equal-weight return from date → next_date
        period_rets = []
        for sym in current_holdings:
            p0 = prices.loc[date,      sym] if sym in prices.columns else np.nan
            p1 = prices.loc[next_date, sym] if sym in prices.columns else np.nan
            if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                period_rets.append(np.log(p1 / p0))

        if not period_rets:
            continue

        avg_ret = np.mean(period_rets)
        net_ret = avg_ret - fee_cost
        portfolio_value *= np.exp(net_ret)

        trade_log.append({
            "date":            date,
            "gross_ret":       avg_ret,
            "fee_cost":        fee_cost,
            "net_ret":         net_ret,
            "n_available":     len(available),
            "portfolio_value": portfolio_value,
            "holdings":        sorted(top_n),
        })

    if len(trade_log) < 5:
        return {"error": "too few periods"}

    df_t       = pd.DataFrame(trade_log)
    net_rets   = df_t["net_ret"].values
    n_days     = (rebal_dates[-1] - rebal_dates[0]).days or 1

    total_ret    = (portfolio_value / capital - 1) * 100
    annual_ret   = ((portfolio_value / capital) ** (365 / n_days) - 1) * 100
    daily_ret    = ((portfolio_value / capital) ** (1 / n_days) - 1) * 100

    periods_year = 365 / rebal_days
    if len(net_rets) > 1 and net_rets.std() > 1e-9:
        sharpe = float((net_rets.mean() / net_rets.std()) * np.sqrt(periods_year))
    else:
        sharpe = 0.0

    eq          = np.exp(np.cumsum(net_rets))
    running_max = np.maximum.accumulate(eq)
    max_dd      = float(((eq - running_max) / running_max).min() * 100)
    win_rate    = float((net_rets > 0).mean())

    return {
        "total_return_pct":  total_ret,
        "annual_return_pct": annual_ret,
        "daily_return_pct":  daily_ret,
        "sharpe":            sharpe,
        "max_drawdown_pct":  max_dd,
        "win_rate":          win_rate,
        "n_periods":         len(trade_log),
        "final_value":       portfolio_value,
        "trades":            df_t,
    }


def print_result(lb, np_, rb, r):
    print(
        f"{lb:>10} {np_:>6} {rb:>6}  "
        f"{r['total_return_pct']:>+10.1f}  "
        f"{r['annual_return_pct']:>+8.1f}  "
        f"{r['daily_return_pct']:>+8.3f}  "
        f"{r['sharpe']:>7.2f}  "
        f"{r['max_drawdown_pct']:>8.1f}  "
        f"{r['win_rate']:>7.1%}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback",    type=int,   default=None)
    parser.add_argument("--n-positions", type=int,   default=None)
    parser.add_argument("--rebal-days",  type=int,   default=None)
    parser.add_argument("--capital",     type=float, default=200.0)
    parser.add_argument("--fee-pct",     type=float, default=FEE_PCT)
    parser.add_argument("--major-only",  action="store_true",
                        help="Restrict universe to ~30 established large-caps")
    parser.add_argument("--start-date",  type=str,   default=None,
                        help="Only use data from this date onward (YYYY-MM-DD)")
    args = parser.parse_args()

    print("Loading daily prices...")
    prices = load_daily_prices(DATA_DIR, major_only=args.major_only)
    if args.start_date:
        prices = prices.loc[args.start_date:]
    print(f"  {len(prices.columns)} symbols  |  {len(prices)} days  "
          f"({prices.index[0].date()} → {prices.index[-1].date()})")

    single = args.lookback is not None and args.n_positions is not None and args.rebal_days is not None

    if single:
        r = run_backtest(prices, args.lookback, args.n_positions,
                         args.rebal_days, args.capital, args.fee_pct)
        if "error" in r:
            print(f"Error: {r['error']}")
            return
        print(f"\nlookback={args.lookback}d  positions={args.n_positions}  "
              f"rebal={args.rebal_days}d  capital=${args.capital}  fee={args.fee_pct:.3%}/side")
        print(f"  Total return:   {r['total_return_pct']:+.2f}%")
        print(f"  Annual return:  {r['annual_return_pct']:+.2f}%")
        print(f"  Daily avg:      {r['daily_return_pct']:+.3f}%")
        print(f"  Sharpe:         {r['sharpe']:.2f}")
        print(f"  Max drawdown:   {r['max_drawdown_pct']:.2f}%")
        print(f"  Win rate:       {r['win_rate']:.1%}")
        print(f"  Final value:    ${r['final_value']:.2f}  (started ${args.capital:.2f})")
        print(f"  Periods:        {r['n_periods']}")

        print("\nLast 10 rebalances:")
        cols = ["date", "gross_ret", "fee_cost", "net_ret", "portfolio_value"]
        print(r["trades"][cols].tail(10).to_string(index=False, float_format="{:+.4f}".format))
    else:
        lookbacks  = [args.lookback]  if args.lookback    else [3, 7, 14, 30]
        n_pos_list = [args.n_positions] if args.n_positions else [3, 5, 10]
        rebal_list = [args.rebal_days]  if args.rebal_days  else [1, 3, 7]

        print(f"\nCapital: ${args.capital}  |  Fee: {args.fee_pct:.3%}/side\n")
        hdr = f"{'Lookback':>10} {'N_pos':>6} {'Rebal':>6}  {'TotalRet%':>10}  {'Ann%':>8}  {'Daily%':>8}  {'Sharpe':>7}  {'MaxDD%':>8}  {'WinRate':>7}"
        print(hdr)
        print("-" * len(hdr))

        best = {"sharpe": -np.inf, "params": None}
        for lb, np_, rb in product(lookbacks, n_pos_list, rebal_list):
            r = run_backtest(prices, lb, np_, rb, args.capital, args.fee_pct)
            if "error" in r:
                continue
            print_result(lb, np_, rb, r)
            if r["sharpe"] > best["sharpe"]:
                best = {"sharpe": r["sharpe"], "params": (lb, np_, rb), "result": r}

        if best["params"]:
            lb, np_, rb = best["params"]
            print(f"\nBest Sharpe {best['sharpe']:.2f}: lookback={lb}d, positions={np_}, rebal={rb}d")
            print(f"  Total return: {best['result']['total_return_pct']:+.1f}%  |  "
                  f"Annual: {best['result']['annual_return_pct']:+.1f}%  |  "
                  f"Max DD: {best['result']['max_drawdown_pct']:.1f}%")


if __name__ == "__main__":
    main()
