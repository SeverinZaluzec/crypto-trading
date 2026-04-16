"""
Exchange simulator for walk-forward evaluation.

Takes model predictions on a test fold and simulates realistic trading:
  - Asymmetric fees: maker entry (0.25%) + configurable exit fee
  - Spread-based slippage where available
  - No short selling
  - No-overlap: once in a position, waits horizon bars before re-entering

Usage:
    from simulator import simulate, print_summary

    # After predict_proba, attach probas to test_df:
    valid = test_df[LABEL_COL].notna()
    test_df = test_df.copy()
    test_df.loc[valid, "proba"] = predict_proba(model, test_df, ...)

    trades, summary = simulate(test_df, horizon=60)
    print_summary(summary)
"""

import numpy as np
import pandas as pd

from dataset import FWD_RETURN_COL, SLIPPAGE_COL


# ── Core simulation ─────────────────────────────────────────────────────────────

def simulate(
    df:                  pd.DataFrame,
    horizon:             int,
    proba_col:           str   = "proba",
    threshold:           float = 0.5,
    fee_pct:             float = 0.004,   # per side (Kraken taker) — used if fee_pct_exit is None
    fee_pct_exit:        float | None = None,  # exit fee per side; None = same as fee_pct
    fwd_return_col:      str   = FWD_RETURN_COL,
    slippage_col:        str   = SLIPPAGE_COL,
    exit_mode:           str   = "fixed",       # "fixed", "touch_tp", or "limit_entry"
    tp_log:              float | None = None,   # take-profit in log-return units; None = fee_rt_log
    trail_log:           float | None = None,   # trailing stop distance in log-return units; None = disabled
    max_trades_per_day:  int   | None = None,   # per-symbol daily trade cap; None = unlimited
    limit_offset:        float | None = None,   # limit_entry: offset below close (None = spread/2)
    sl_pct:              float | None = None,   # limit_entry: stoploss % below entry (None = no SL)
    fill_bars:           int          = 1,      # limit_entry: bars to wait for fill (1 = next bar only)
    use_spread_slippage: bool         = True,   # deduct spread_mean as round-trip slippage
    max_spread:          float        = 0.005,  # skip bars where spread > this (0.5%)
) -> tuple[pd.DataFrame, dict]:
    """
    Simulate trading on a test fold.

    Parameters
    ----------
    df : pd.DataFrame
        Test fold with columns: symbol, timestamp, close, fwd_return,
        slippage_pct, and proba (model output, NaN where not predicted).
    horizon : int
        Bars between entry and forced exit (must match dataset horizon).
    threshold : float
        Minimum proba to trigger an entry.
    fee_pct : float
        Entry fee per side. If fee_pct_exit is None, also used for exit.
    fee_pct_exit : float or None
        Exit fee per side. Use 0.0025 (maker) for limit-exit modes (touch_tp),
        0.004 (taker) for fixed/market exits. None = same as fee_pct.
        Round-trip cost = log(1+fee_pct) + log(1+fee_pct_exit).
    exit_mode : str
        "fixed"       — exit at exactly bar i+horizon (original behaviour).
        "touch_tp"    — exit as soon as gross return exceeds tp_log, otherwise
                        hold to horizon. Aligns with touch labels.
        "limit_entry" — place a limit order below close[i]; fill check via
                        low[i+1] <= limit_price. Unfilled = no trade. After
                        fill, hold to horizon or stoploss (sl_pct).
    tp_log : float or None
        Take-profit target in log-return units. Only used when
        exit_mode="touch_tp". Defaults to fee_rt_log (break-even after fees).
    trail_log : float or None
        Trailing stop distance in log-return units. The stop trails the
        highest close seen since entry: stop = peak * exp(-trail_log).
        Works in any exit_mode — checked on every bar alongside touch_tp.
        Example: trail_log=np.log(1.005) → 0.5% trail.
    max_trades_per_day : int or None
        Maximum entries per symbol per calendar day. Prevents the compounding
        blowup seen when low thresholds generate thousands of trades per fold.
        Example: max_trades_per_day=3 → at most 3 trades per symbol per day.

    Returns
    -------
    trades : pd.DataFrame
        One row per executed trade.
    summary : dict
        Aggregate performance metrics.
    """
    _fee_exit = fee_pct_exit if fee_pct_exit is not None else fee_pct
    fee_rt_log = np.log(1 + fee_pct) + np.log(1 + _fee_exit)
    _tp = tp_log if tp_log is not None else fee_rt_log
    _use_scan = (exit_mode == "touch_tp") or (trail_log is not None)
    _limit_entry = (exit_mode == "limit_entry")
    _trail_decay = np.exp(-trail_log) if trail_log is not None else None

    trade_rows = []

    for symbol, mkt in df.groupby("symbol", sort=False, observed=True):
        mkt        = mkt.reset_index(drop=True)
        n          = len(mkt)
        proba_arr  = mkt[proba_col].to_numpy(dtype=np.float64, na_value=np.nan)
        fwd_arr    = mkt[fwd_return_col].to_numpy(dtype=np.float64, na_value=np.nan)
        close_arr  = mkt["close"].to_numpy(dtype=np.float64)
        low_arr    = mkt["low"].to_numpy(dtype=np.float64) if "low" in mkt.columns else None
        spread_arr = (mkt["spread_mean"].to_numpy(dtype=np.float64, na_value=np.nan)
                      if "spread_mean" in mkt.columns else None)
        slip_arr   = (mkt[slippage_col].to_numpy(dtype=np.float64, na_value=np.nan)
                      if slippage_col in mkt.columns else np.full(n, np.nan))
        ts_vals    = mkt["timestamp"].to_numpy()   # numpy datetime64 array
        ts_dates   = pd.to_datetime(ts_vals).date  # list of date objects for daily cap

        # ── Candidate filtering (vectorised) ──────────────────────────────────
        # Only bars with valid proba >= threshold AND valid fwd_return are candidates.
        # This skips the vast majority of bars without any Python overhead.
        candidate_idx = np.where(
            (~np.isnan(proba_arr)) & (~np.isnan(fwd_arr)) & (proba_arr >= threshold)
        )[0]

        in_position_until = -1
        daily_trade_count: dict = {}

        for i in candidate_idx:
            if i <= in_position_until:
                continue

            if max_trades_per_day is not None:
                trade_date = ts_dates[i]
                if daily_trade_count.get(trade_date, 0) >= max_trades_per_day:
                    continue

            exit_bar       = min(i + horizon, n - 1)
            actual_fwd_ret = fwd_arr[i]

            if _limit_entry:
                # ── Limit order fill check ─────────────────────────────────
                if low_arr is None:
                    pass  # fall through to fixed exit if no low data
                else:
                    # Compute limit price: close[i] minus offset
                    sp = (float(spread_arr[i])
                          if spread_arr is not None and not np.isnan(spread_arr[i])
                          else 0.0)
                    offset = limit_offset if limit_offset is not None else sp / 2
                    limit_price = close_arr[i] * (1.0 - offset)

                    # Search for fill within fill_bars bars
                    fill_bar = None
                    for fb in range(i + 1, min(i + 1 + fill_bars, n)):
                        if low_arr[fb] <= limit_price:
                            fill_bar = fb
                            break
                    if fill_bar is None:
                        continue  # order didn't fill — no trade

                    # Filled: compute return from limit_price to exit
                    sl_price = (limit_price * (1.0 - sl_pct)
                                if sl_pct is not None else -np.inf)
                    exit_price = close_arr[min(i + horizon, n - 1)]

                    for k in range(fill_bar, min(i + horizon, n - 1) + 1):
                        if low_arr[k] <= sl_price:
                            exit_price = sl_price
                            exit_bar = k
                            break

                    actual_fwd_ret = np.log(exit_price / limit_price)

            elif _use_scan:
                # ── Vectorised forward scan ────────────────────────────────
                end           = min(i + horizon + 1, n)
                future_closes = close_arr[i + 1 : end]

                if len(future_closes) > 0:
                    entry_c    = close_arr[i]
                    gross_rets = np.log(future_closes / entry_c)

                    # Running peak from entry close (for trailing stop)
                    peaks = np.maximum.accumulate(
                        np.concatenate(([entry_c], future_closes))
                    )[1:]

                    exit_k = None
                    if exit_mode == "touch_tp":
                        tp_hits = np.where(gross_rets >= _tp)[0]
                        if trail_log is not None:
                            tr_hits = np.where(future_closes <= peaks * _trail_decay)[0]
                            all_hits = np.concatenate([tp_hits, tr_hits])
                            if len(all_hits):
                                exit_k = int(all_hits.min())
                        elif len(tp_hits):
                            exit_k = int(tp_hits[0])
                    elif trail_log is not None:
                        tr_hits = np.where(future_closes <= peaks * _trail_decay)[0]
                        if len(tr_hits):
                            exit_k = int(tr_hits[0])

                    if exit_k is not None:
                        exit_bar       = i + 1 + exit_k
                        actual_fwd_ret = float(gross_rets[exit_k])

            # Spread slippage: buy at ask, sell at bid → full spread is round-trip cost
            if use_spread_slippage and spread_arr is not None and not np.isnan(spread_arr[i]):
                sp_cost = float(spread_arr[i])
                if sp_cost > max_spread:
                    continue   # skip — spread too wide at entry time
                slip = sp_cost
            elif not np.isnan(slip_arr[i]):
                slip = min(float(slip_arr[i]), 0.02)
            else:
                slip = 0.0
            net_pnl = actual_fwd_ret - fee_rt_log - slip

            trade_rows.append({
                "symbol":       symbol,
                "timestamp":    ts_vals[i],
                "proba":        float(proba_arr[i]),
                "gross_return": float(actual_fwd_ret),
                "fees":         fee_rt_log,
                "slippage":     slip,
                "net_pnl":      net_pnl,
                "win":          net_pnl > 0,
                "bars_held":    exit_bar - i,
            })

            in_position_until = exit_bar
            if max_trades_per_day is not None:
                daily_trade_count[trade_date] = daily_trade_count.get(trade_date, 0) + 1

    if not trade_rows:
        empty = pd.DataFrame(columns=[
            "symbol", "timestamp", "proba", "gross_return",
            "fees", "slippage", "net_pnl", "win", "bars_held"
        ])
        return empty, _empty_summary()

    trades = pd.DataFrame(trade_rows)
    summary = _compute_summary(trades)
    return trades, summary


# ── Metrics ─────────────────────────────────────────────────────────────────────

def _compute_summary(trades: pd.DataFrame) -> dict:
    pnl = trades["net_pnl"].values

    # Per-trade Sharpe (t-statistic: mean / stderr). Returns 0 if fewer than
    # 10 trades or std is degenerate (e.g. all trades hit same TP exactly).
    if len(pnl) < 10 or pnl.std() < 1e-6:
        sharpe = 0.0
    else:
        sharpe = float((pnl.mean() / pnl.std()) * np.sqrt(len(pnl)))

    # Fixed-size equity curve: assumes 1 unit risked per trade regardless of
    # concurrent positions. Avoids the multi-symbol compounding blowup where
    # simultaneous trades across 50 symbols each "reinvest the full account".
    # total_return_pct here = sum of per-trade net log-returns → expm1 for %.
    fixed_equity = float(np.expm1(pnl.sum()) * 100)

    # Max drawdown on fixed-size equity curve
    eq_curve = np.exp(np.cumsum(pnl))
    running_max = np.maximum.accumulate(eq_curve)
    drawdowns = (eq_curve - running_max) / running_max
    max_dd = float(drawdowns.min())

    return {
        "n_trades":         len(trades),
        "win_rate":         float(trades["win"].mean()),
        "total_return_pct": fixed_equity,
        "mean_pnl_pct":     float(np.expm1(pnl.mean()) * 100),
        "sharpe":           float(sharpe),
        "max_drawdown_pct": float(max_dd * 100),
        "markets_traded":   int(trades["symbol"].nunique()),
        "mean_proba":       float(trades["proba"].mean()),
    }


def _empty_summary() -> dict:
    return {k: 0.0 for k in [
        "n_trades", "win_rate", "total_return_pct", "mean_pnl_pct",
        "sharpe", "max_drawdown_pct", "markets_traded", "mean_proba"
    ]}


# ── Threshold sweep ─────────────────────────────────────────────────────────────

def sweep_threshold(
    df:                  pd.DataFrame,
    horizon:             int,
    thresholds:          list[float] | None = None,
    exit_mode:           str   = "fixed",
    tp_log:              float | None = None,
    trail_log:           float | None = None,
    max_trades_per_day:  int   | None = None,
    fill_bars:           int          = 1,
    fee_pct_exit:        float | None = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Run simulate() across a range of thresholds.
    Returns a DataFrame with one row per threshold — useful for picking
    the best operating point.

    exit_mode, tp_log, and trail_log are passed through to simulate() for
    every threshold. See simulate() docstring for details.
    """
    if thresholds is None:
        thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

    rows = []
    for t in thresholds:
        trades, summary = simulate(
            df, horizon=horizon, threshold=t,
            exit_mode=exit_mode, tp_log=tp_log, trail_log=trail_log,
            max_trades_per_day=max_trades_per_day,
            fill_bars=fill_bars,
            fee_pct_exit=fee_pct_exit,
            **kwargs,
        )
        rows.append({"threshold": t, **summary})

    return pd.DataFrame(rows)


# ── Display ─────────────────────────────────────────────────────────────────────

def print_summary(summary: dict, threshold: float | None = None) -> None:
    label = f"threshold={threshold:.2f}  " if threshold is not None else ""
    print(f"\n── Simulation results  {label}" + "─" * 30)
    print(f"  Trades:          {summary['n_trades']:,}  ({summary['markets_traded']} markets)")
    print(f"  Win rate:        {summary['win_rate']:.1%}")
    print(f"  Total return:    {summary['total_return_pct']:+.2f}%")
    print(f"  Mean PnL/trade:  {summary['mean_pnl_pct']:+.3f}%")
    print(f"  Sharpe:          {summary['sharpe']:.2f}")
    print(f"  Max drawdown:    {summary['max_drawdown_pct']:.2f}%")
    print(f"  Mean proba:      {summary['mean_proba']:.3f}")
