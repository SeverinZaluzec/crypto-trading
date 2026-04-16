"""
Walk-forward LightGBM baseline sweep.

Same fold structure as fold_sweep.py but replaces the TCN with LightGBM.
Each row is treated independently (no sequence windowing needed).
Trains in seconds per fold — full 60-fold sweep runs in a few minutes.

Results:
  results/lgbm_{tag}_fold_results.csv   — one row per (fold, threshold)
  results/lgbm_{tag}_summary.csv        — best-threshold row per fold

Usage:
    python lgbm_sweep.py
    python lgbm_sweep.py --parquet /path/to/dataset.parquet --tag h60_dz
    python lgbm_sweep.py --workers 4
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score
from concurrent.futures import ProcessPoolExecutor, as_completed

from walk_forward import WalkForwardSplitter
from data_loader import FEATURE_COLS_ALL, FEATURE_COLS_ALL_MARKET
from dataset import LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL
from simulator import sweep_threshold
import config


# ── Fold worker (module-level for pickling) ────────────────────────────────────

def _run_fold(args: dict) -> dict:
    """Run a single fold in a worker process. All state passed via args dict."""
    import pandas as pd
    import numpy as np
    import lightgbm as lgb
    import duckdb
    from sklearn.metrics import roc_auc_score, precision_score
    from simulator import sweep_threshold
    from dataset import LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL

    fold_idx    = args["fold_idx"]
    train_start = args["train_start"]
    train_end   = args["train_end"]
    test_start  = args["test_start"]
    test_end    = args["test_end"]
    parquet     = args["parquet"]
    feature_cols     = args["feature_cols"]
    use_label        = args["use_label"]
    top_symbols      = args["top_symbols"]
    lgb_params       = args["lgb_params"]
    max_train_rows   = args["max_train_rows"]
    horizon          = args["horizon"]
    max_trades_per_day = args["max_trades_per_day"]
    exit_mode        = args["exit_mode"]
    tp_log           = args["tp_log"]
    trail_log        = args["trail_log"]
    fee_pct              = args.get("fee_pct", 0.004)
    limit_offset         = args.get("limit_offset")
    sl_pct               = args.get("sl_pct")
    fill_proba_parquet   = args.get("fill_proba_parquet")
    fill_proba_threshold = args.get("fill_proba_threshold")

    # label_nodz is derived from label_fwd at query time; not a stored column
    derive_label_nodz = (use_label == "label_nodz")
    needed_cols = feature_cols + [LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL,
                                  "timestamp", "symbol", "close", "high", "low"]
    if not derive_label_nodz:
        needed_cols.append(use_label)
    needed_cols = list(dict.fromkeys(needed_cols))  # deduplicate
    col_sql = ", ".join(f'"{c}"' for c in needed_cols)
    if derive_label_nodz:
        col_sql += ', (CASE WHEN "label_fwd" > 0 THEN 1.0 ELSE 0.0 END) AS "label_nodz"'
    label_null_filter = '"label_fwd" IS NOT NULL' if derive_label_nodz else f'"{use_label}" IS NOT NULL'

    sym_filter      = ""
    sim_sym_filter  = ""
    if top_symbols is not None:
        sym_list = ", ".join(f"'{s}'" for s in top_symbols)
        sym_filter = f"AND symbol IN ({sym_list})"
    sim_symbols = args.get("sim_symbols")
    if sim_symbols is not None:
        sim_list = ", ".join(f"'{s}'" for s in sim_symbols)
        sim_sym_filter = f"AND symbol IN ({sim_list})"

    # Sample labelled training rows directly in DuckDB — never loads full window into RAM
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    train_df = con.execute(f"""
        SELECT * FROM (
            SELECT {col_sql} FROM read_parquet('{parquet}')
            WHERE timestamp >= '{train_start}' AND timestamp < '{train_end}'
              AND {label_null_filter}
              {sym_filter}
        ) USING SAMPLE {max_train_rows} ROWS (reservoir, 42)
    """).df()
    con.close()

    # Test set: load fully (needed for simulator sweep across all bars)
    # Use sim_sym_filter if set (trade only liquid coins), otherwise sym_filter
    test_sym_filter = sim_sym_filter if sim_sym_filter else sym_filter
    test_df = duckdb.query(f"""
        SELECT {col_sql} FROM read_parquet('{parquet}')
        WHERE timestamp >= '{test_start}' AND timestamp < '{test_end}'
          {test_sym_filter}
    """).df()

    if len(train_df) == 0 or len(test_df) == 0:
        return {"fold_idx": fold_idx, "skipped": True, "log": "  Skipping — empty split."}

    # Ensure timestamp is datetime (DuckDB may return as object)
    test_df["timestamp"] = pd.to_datetime(test_df["timestamp"])

    # ── Merge fill_proba (mask applied after probas attached below) ───────────
    if fill_proba_parquet and fill_proba_threshold is not None:
        fp = duckdb.query(f"""
            SELECT symbol, timestamp, fill_proba
            FROM read_parquet('{fill_proba_parquet}')
            WHERE timestamp >= '{test_start}' AND timestamp < '{test_end}'
        """).df()
        fp["timestamp"] = pd.to_datetime(fp["timestamp"])
        test_df = test_df.merge(fp, on=["symbol", "timestamp"], how="left")

    # ── Prepare train ─────────────────────────────────────────────────────────
    X_train = np.nan_to_num(train_df[feature_cols].values.astype(np.float32), nan=0.0)
    y_train = train_df[use_label].values.astype(int)

    pos_rate = y_train.mean()
    scale_pos_weight = (1 - pos_rate) / (pos_rate + 1e-9)

    # ── Prepare test ──────────────────────────────────────────────────────────
    test_labelled = test_df[LABEL_COL].notna()
    X_test = np.nan_to_num(
        test_df.loc[test_labelled, feature_cols].values.astype(np.float32), nan=0.0
    )
    y_test = test_df.loc[test_labelled, LABEL_COL].values.astype(int)

    # ── Train ─────────────────────────────────────────────────────────────────
    model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pos_weight)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
    )
    if fold_idx == 0:
        imp = sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1])
        print("\n── Feature importances (fold 0) " + "─" * 30)
        for name, score in imp:
            print(f"  {name:<35s} {score:>6}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    proba_test = model.predict_proba(pd.DataFrame(X_test, columns=feature_cols))[:, 1]

    auc     = roc_auc_score(y_test, proba_test)
    prec_50 = precision_score(y_test, (proba_test >= 0.5).astype(int), zero_division=0)
    prec_75 = precision_score(y_test, (proba_test >= 0.75).astype(int), zero_division=0)

    # ── Attach probas ─────────────────────────────────────────────────────────
    test_df = test_df.copy()
    test_df["proba"] = np.nan
    test_df.loc[test_labelled, "proba"] = proba_test

    # ── Apply fill_proba mask ─────────────────────────────────────────────────
    if fill_proba_parquet and fill_proba_threshold is not None and "fill_proba" in test_df.columns:
        low_fill = test_df["fill_proba"].notna() & (test_df["fill_proba"] < fill_proba_threshold)
        test_df.loc[low_fill, "proba"] = np.nan

    # ── Predictions for exit_sweep ────────────────────────────────────────────
    sim_cols = ["timestamp", "symbol", "close", "high", "low", FWD_RETURN_COL, "proba", "spread_mean"]
    preds_df = test_df[[c for c in sim_cols if c in test_df.columns]].copy()

    # ── Threshold sweep ───────────────────────────────────────────────────────
    sweep = sweep_threshold(
        test_df, horizon=horizon,
        exit_mode=exit_mode, tp_log=tp_log, trail_log=trail_log,
        max_trades_per_day=max_trades_per_day,
        fee_pct=fee_pct,
        limit_offset=limit_offset,
        sl_pct=sl_pct,
        fill_bars=args.get("fill_bars", 1),
    )

    detail_rows = []
    for _, row in sweep.iterrows():
        detail_rows.append({
            "fold_idx":    fold_idx,
            "train_start": train_start.date(),
            "train_end":   train_end.date(),
            "test_start":  test_start.date(),
            "test_end":    test_end.date(),
            "pos_rate":    pos_rate,
            "auc":         auc,
            "prec_at_50":  prec_50,
            "prec_at_75":  prec_75,
            **row.to_dict(),
        })

    best_row = sweep.loc[sweep["mean_pnl_pct"].idxmax()]
    log_msg = (
        f"  Fold {fold_idx+1}: pos_rate={pos_rate:.3f}  AUC={auc:.4f}  "
        f"prec@0.75={prec_75:.3f}  "
        f"best_thresh={best_row['threshold']:.2f}  "
        f"mean_pnl={best_row['mean_pnl_pct']:+.3f}%  "
        f"win_rate={best_row['win_rate']:.1%}  "
        f"n_trades={int(best_row['n_trades'])}"
    )

    return {
        "fold_idx":    fold_idx,
        "skipped":     False,
        "detail_rows": detail_rows,
        "preds_df":    preds_df,
        "log":         log_msg,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",            default=None)
    parser.add_argument("--tag",                default=None)
    parser.add_argument("--horizon",            default=None,  type=int)
    parser.add_argument("--label",              default=None,  choices=["label", "label_dz", "label_nodz", "label_cluster", "label_swing_entry", "label_swing_exit", "label_dip_rip"])
    parser.add_argument("--max-trades-per-day", default=None,  type=int)
    parser.add_argument("--workers",            default=4,     type=int,
                        help="Parallel fold workers (default: 4)")
    parser.add_argument("--symbols-file",       default=None,
                        help="Path to newline-separated symbol list (output of a prior sweep)")
    parser.add_argument("--exit-mode",          default=None,  choices=["fixed", "touch_tp", "limit_entry"],
                        help="Exit mode: fixed (default) or touch_tp")
    parser.add_argument("--tp-pct",             default=None,  type=float,
                        help="Take-profit target as gross %% (e.g. 0.3 = 0.3%%)")
    parser.add_argument("--trail-pct",          default=None,  type=float,
                        help="Trailing stop distance as %% (e.g. 0.5 = 0.5%%)")
    parser.add_argument("--max-spread",         default=None,  type=float,
                        help="Max median fractional spread to include a symbol (e.g. 0.00045)")
    parser.add_argument("--market-features",    action="store_true",
                        help="Use extended feature set including cross-market aggregates")
    parser.add_argument("--fee-pct",            default=None,  type=float,
                        help="Taker fee per side as fraction (default: 0.004). Kraken taker=0.0026, maker=0.0016")
    parser.add_argument("--max-spread-sim",     default=None,  type=float,
                        help="Separate spread filter for simulation only (train on all coins, trade only liquid)")
    parser.add_argument("--limit-offset",       default=None,  type=float,
                        help="limit_entry: fixed offset below close to place limit (e.g. 0.001). Default: spread/2")
    parser.add_argument("--fill-bars",          default=None,  type=int,
                        help="limit_entry: bars to search for fill after signal (default: 1)")
    parser.add_argument("--sl-pct",             default=None,  type=float,
                        help="limit_entry: stoploss %% below entry price (e.g. 0.003 = 0.3%%)")
    parser.add_argument("--fill-proba-parquet",    default="data/fill_proba.parquet",
                        help="Path to fill_proba.parquet from train_fill_model.py")
    parser.add_argument("--fill-proba-threshold",  default=None, type=float,
                        help="Minimum fill_proba to allow entry (e.g. 0.5). None = disabled")
    args = parser.parse_args()

    PARQUET            = args.parquet            or config.PARQUET
    HORIZON            = args.horizon            or config.HORIZON
    USE_LABEL          = args.label              or config.LABEL
    MAX_TRADES_PER_DAY = (args.max_trades_per_day if args.max_trades_per_day is not None
                          else config.MAX_TRADES_PER_DAY) or None

    _exit_mode  = args.exit_mode  or config.LGBM_EXIT_MODE
    _tp_pct     = args.tp_pct     if args.tp_pct     is not None else config.LGBM_TP_PCT
    _trail_pct  = args.trail_pct  if args.trail_pct  is not None else config.LGBM_TRAIL_PCT
    EXIT_MODE   = _exit_mode
    TP_LOG      = np.log(1 + _tp_pct    / 100) if _tp_pct    is not None else None
    TRAIL_LOG   = np.log(1 + _trail_pct / 100) if _trail_pct is not None else None
    MAX_SPREAD  = args.max_spread if args.max_spread is not None else config.LGBM_MAX_SPREAD
    FEE_PCT        = args.fee_pct      if args.fee_pct      is not None else config.LGBM_FEE_PCT
    LIMIT_OFFSET   = args.limit_offset if args.limit_offset is not None else None
    SL_PCT         = args.sl_pct       if args.sl_pct       is not None else None
    FILL_BARS      = args.fill_bars    if args.fill_bars    is not None else 1
    FILL_PROBA_PARQUET    = args.fill_proba_parquet
    FILL_PROBA_THRESHOLD  = args.fill_proba_threshold
    CUTOFF             = config.CUTOFF
    RESULTS_DIR        = config.RESULTS_DIR
    TAG                = args.tag or os.path.splitext(os.path.basename(PARQUET))[0]
    N_WORKERS          = args.workers
    TOP_N_MARKETS      = config.TOP_N_MARKETS
    MAX_TRAIN_ROWS     = config.LGBM_MAX_TRAIN_ROWS
    SYMBOLS_FILE       = args.symbols_file

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # LightGBM n_jobs: divide cores across workers to avoid oversubscription
    lgb_n_jobs = max(1, (os.cpu_count() or 4) // N_WORKERS)

    LGB_PARAMS = dict(
        objective        = "binary",
        metric           = "auc",
        n_estimators     = config.LGBM_N_ESTIMATORS,
        learning_rate    = config.LGBM_LEARNING_RATE,
        num_leaves       = config.LGBM_NUM_LEAVES,
        min_child_samples= 50,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        reg_alpha        = 0.1,
        reg_lambda       = 0.1,
        n_jobs           = lgb_n_jobs,
        verbose          = -1,
    )

    print(f"Parquet           : {PARQUET}")
    print(f"Tag               : {TAG}")
    print(f"Label             : {USE_LABEL}")
    print(f"Exit mode         : {EXIT_MODE}"
          + (f"  tp={_tp_pct}%"    if TP_LOG    is not None else "")
          + (f"  trail={_trail_pct}%" if TRAIL_LOG is not None else ""))
    print(f"Max trades/day    : {MAX_TRADES_PER_DAY or 'unlimited'}")
    print(f"Top N markets     : {TOP_N_MARKETS or 'all'}")
    print(f"Workers           : {N_WORKERS}  (lgbm n_jobs={lgb_n_jobs})")

    # ── Load fold dates ────────────────────────────────────────────────────────
    print("Reading timestamps to build fold schedule...")
    ts = pd.read_parquet(PARQUET, columns=["timestamp", "symbol", "ATR_pct", "n_trades_norm", "spread_mean"])
    ts = ts[ts["timestamp"] >= CUTOFF]
    t_min, t_max = ts["timestamp"].min(), ts["timestamp"].max()

    if SYMBOLS_FILE is not None:
        with open(SYMBOLS_FILE) as f:
            top_symbols = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(top_symbols)} symbols from {SYMBOLS_FILE}")
    else:
        sym_stats = ts.groupby("symbol").agg(
            n_bars        =("ATR_pct",      "count"),
            median_atr    =("ATR_pct",      "median"),
            trade_cover   =("n_trades_norm", lambda x: x.notna().mean()),
            median_spread =("spread_mean",   "median"),
        )

        pool = sym_stats.copy()

        if MAX_SPREAD is not None:
            pool = pool[pool["median_spread"] <= MAX_SPREAD]
            print(f"Spread filter (<={MAX_SPREAD:.5f}): {len(pool)}/{len(sym_stats)} symbols pass")

        pool = pool[pool["trade_cover"] >= 0.50]
        print(f"Liquidity filter (trade_cover>=50%%): {len(pool)} symbols remain")

        if TOP_N_MARKETS is not None:
            pool = pool.nlargest(TOP_N_MARKETS, "median_atr")
            print(f"Keeping top {TOP_N_MARKETS} by volatility")

        top_symbols = pool.index.tolist() if len(pool) < len(sym_stats) else None
        if top_symbols is not None:
            print(f"Active symbols ({len(top_symbols)}): {', '.join(top_symbols[:10])}"
                  + (" ..." if len(top_symbols) > 10 else ""))

    # Simulation-only spread filter: train on all, trade only these
    MAX_SPREAD_SIM = args.max_spread_sim if args.max_spread_sim is not None else None
    sim_symbols = None
    if MAX_SPREAD_SIM is not None:
        ts2 = pd.read_parquet(PARQUET, columns=["symbol", "spread_mean"])
        sim_stats = ts2.groupby("symbol")["spread_mean"].median()
        sim_symbols = sim_stats[sim_stats <= MAX_SPREAD_SIM].index.tolist()
        print(f"Sim spread filter (<={MAX_SPREAD_SIM:.5f}): {len(sim_symbols)} symbols for trading")
        del ts2
    del ts

    splitter   = WalkForwardSplitter(train_days=config.LGBM_TRAIN_DAYS,
                                     test_days=config.LGBM_TEST_DAYS)
    fold_dates = list(splitter.iter_dates(t_min, t_max))
    n_folds    = len(fold_dates)
    print(f"Total folds: {n_folds}  ({t_min:%Y-%m-%d} → {t_max:%Y-%m-%d})\n")

    detail_path  = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_fold_results.csv")
    summary_path = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_summary.csv")
    preds_path   = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_predictions.feather")

    feature_cols = FEATURE_COLS_ALL_MARKET if args.market_features else FEATURE_COLS_ALL

    # ── Build fold args ────────────────────────────────────────────────────────
    fold_args = [
        {
            "fold_idx":          i,
            "train_start":       train_start,
            "train_end":         train_end,
            "test_start":        test_start,
            "test_end":          test_end,
            "parquet":           PARQUET,
            "feature_cols":      feature_cols,
            "use_label":         USE_LABEL,
            "top_symbols":       top_symbols,
            "lgb_params":        LGB_PARAMS,
            "max_train_rows":    MAX_TRAIN_ROWS,
            "horizon":           HORIZON,
            "max_trades_per_day": MAX_TRADES_PER_DAY,
            "exit_mode":         EXIT_MODE,
            "tp_log":            TP_LOG,
            "trail_log":         TRAIL_LOG,
            "fee_pct":           FEE_PCT,
            "limit_offset":      LIMIT_OFFSET,
            "sl_pct":            SL_PCT,
            "fill_bars":         FILL_BARS,
            "sim_symbols":       sim_symbols,
            "fill_proba_parquet":   FILL_PROBA_PARQUET,
            "fill_proba_threshold": FILL_PROBA_THRESHOLD,
        }
        for i, (train_start, train_end, test_start, test_end) in enumerate(fold_dates)
    ]

    # ── Parallel fold execution ────────────────────────────────────────────────
    detail_rows = []
    all_preds   = []
    completed   = 0

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(_run_fold, fa): fa["fold_idx"] for fa in fold_args}

        for future in as_completed(futures):
            result = future.result()
            completed += 1
            print(result["log"])

            if result["skipped"]:
                continue

            detail_rows.extend(result["detail_rows"])
            all_preds.append(result["preds_df"])

            # Incremental save after each completed fold
            detail_df = pd.DataFrame(detail_rows).sort_values("fold_idx")
            detail_df.to_csv(detail_path, index=False)
            summary = (
                detail_df.sort_values("mean_pnl_pct", ascending=False)
                .groupby("fold_idx").first().reset_index()
            )
            summary.to_csv(summary_path, index=False)

            print(f"  [{completed}/{n_folds} folds done]")

    # ── Save combined predictions ──────────────────────────────────────────────
    if all_preds:
        preds_df = pd.concat(all_preds, ignore_index=True).reset_index(drop=True)
        preds_df.to_feather(preds_path)
        print(f"Predictions saved → {preds_path}")

        # ── Per-symbol trade stats ─────────────────────────────────────────────
        from simulator import simulate
        trades_df, _ = simulate(preds_df, horizon=HORIZON, threshold=0.70, fee_pct=FEE_PCT)
        if len(trades_df) > 0:
            # Join spread back from preds_df at trade timestamps
            spread_lookup = (
                preds_df[["symbol", "timestamp", "spread_mean"]].dropna(subset=["spread_mean"])
                .drop_duplicates(subset=["symbol", "timestamp"])
            )
            trades_with_spread = trades_df.merge(spread_lookup, on=["symbol", "timestamp"], how="left")

            sym_stats_out = (
                trades_with_spread.groupby("symbol")
                .agg(
                    n_trades      =("net_pnl",      "count"),
                    mean_pnl_pct  =("net_pnl",      lambda x: float(np.expm1(x.mean()) * 100)),
                    win_rate      =("win",           "mean"),
                    median_spread =("spread_mean",   "median"),
                )
                .sort_values("n_trades", ascending=False)
                .reset_index()
            )

            stats_path  = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_symbol_stats.csv")
            active_path = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_active_symbols.txt")

            sym_stats_out.to_csv(stats_path, index=False)
            with open(active_path, "w") as f:
                f.write("\n".join(sym_stats_out["symbol"].tolist()))

            print(f"\nPer-symbol stats saved → {stats_path}")
            print(sym_stats_out.to_string(index=False))

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n── LightGBM sweep complete ─────────────────────────────────────────")
    summary = pd.read_csv(summary_path)
    print(summary[["fold_idx", "test_start", "test_end", "auc", "prec_at_75",
                   "threshold", "mean_pnl_pct", "sharpe", "win_rate",
                   "n_trades"]].to_string(index=False))

    print(f"\nMedian mean_pnl_pct: {summary['mean_pnl_pct'].median():+.3f}%")
    print(f"Folds with mean_pnl > 0: {(summary['mean_pnl_pct'] > 0).sum()}/{len(summary)}")
    print(f"Median AUC:          {summary['auc'].median():.4f}")
    print(f"Median Sharpe:       {summary['sharpe'].median():.2f}")
