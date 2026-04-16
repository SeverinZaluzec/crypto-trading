"""
Regime-dependent exit policy sweep.

At each entry bar, classify regime using BBB and eth_ret_4h, then
evaluate different exit policies per regime:
  - trending   : BBB > bbb_thresh AND eth_ret_4h > 0
  - reverting  : everything else

Exit modes tested:
  - fixed horizon (baseline)
  - touch_tp at various TP levels
  - trailing stop at various distances
  - touch_tp + trailing stop combined

Usage:
    python regime_exit_sweep.py --symbols-file data/profitable_symbols.txt
    python regime_exit_sweep.py --bbb-thresh 0.5
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
from walk_forward import WalkForwardSplitter
from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL, FWD_RETURN_COL
from simulator import simulate
import config

# ── Exit configs to test ───────────────────────────────────────────────────────

# (label, exit_mode, tp_pct, trail_pct)
EXIT_CONFIGS = [
    ("fixed",              "fixed",       None,  None),
    ("tp_0.2",             "touch_tp",    0.2,   None),
    ("tp_0.3",             "touch_tp",    0.3,   None),
    ("tp_0.5",             "touch_tp",    0.5,   None),
    ("tp_0.8",             "touch_tp",    0.8,   None),
    ("trail_0.2",          "limit_entry", None,  0.2),
    ("trail_0.3",          "limit_entry", None,  0.3),
    ("trail_0.5",          "limit_entry", None,  0.5),
    ("tp_0.3_trail_0.3",   "touch_tp",    0.3,   0.3),
    ("tp_0.5_trail_0.5",   "touch_tp",    0.5,   0.5),
]

THRESHOLD = 0.75


def _run_fold(args: dict) -> dict:
    import warnings; warnings.filterwarnings("ignore")
    import numpy as np, pandas as pd, duckdb, lightgbm as lgb
    from simulator import simulate
    from data_loader import FEATURE_COLS_ALL
    from dataset import LABEL_COL, FWD_RETURN_COL

    fold_idx    = args["fold_idx"]
    train_start = args["train_start"]
    train_end   = args["train_end"]
    test_start  = args["test_start"]
    test_end    = args["test_end"]
    parquet     = args["parquet"]
    lgb_params  = args["lgb_params"]
    sym_filter  = args["sym_filter"]
    horizon     = args["horizon"]
    max_tpd     = args["max_tpd"]
    fee_pct     = args["fee_pct"]
    fill_bars   = args["fill_bars"]
    max_rows    = args["max_rows"]
    bbb_thresh  = args["bbb_thresh"]
    exit_configs = args["exit_configs"]

    needed = list(dict.fromkeys(
        FEATURE_COLS_ALL + [LABEL_COL, FWD_RETURN_COL,
                            "timestamp", "symbol", "close", "high", "low",
                            "spread_mean", "BBB_20_2.0_2.0", "eth_ret_4h"]
    ))
    col_sql = ", ".join(f'"{c}"' for c in needed)

    train_df = duckdb.query(f"""
        SELECT * FROM (
            SELECT {col_sql} FROM read_parquet('{parquet}')
            WHERE timestamp >= '{train_start}' AND timestamp < '{train_end}'
            {sym_filter}
        ) USING SAMPLE {max_rows} ROWS (reservoir, 42)
    """).df()

    test_df = duckdb.query(f"""
        SELECT {col_sql} FROM read_parquet('{parquet}')
        WHERE timestamp >= '{test_start}' AND timestamp < '{test_end}'
        {sym_filter}
    """).df()
    test_df["timestamp"] = pd.to_datetime(test_df["timestamp"])

    if len(train_df) == 0 or len(test_df) == 0:
        return {"fold_idx": fold_idx, "skipped": True}

    labelled = train_df[LABEL_COL].notna()
    X_tr = np.nan_to_num(train_df.loc[labelled, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr = train_df.loc[labelled, LABEL_COL].values.astype(int)

    test_lab = test_df[LABEL_COL].notna()
    X_te = np.nan_to_num(test_df.loc[test_lab, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_te = test_df.loc[test_lab, LABEL_COL].values.astype(int)

    if len(X_tr) < 50:
        return {"fold_idx": fold_idx, "skipped": True}

    pos_rate = y_tr.mean()
    scale_pw = (1 - pos_rate) / (pos_rate + 1e-9)
    model = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr,
                  eval_set=[(X_te, y_te)],
                  callbacks=[lgb.early_stopping(20, verbose=False),
                             lgb.log_evaluation(-1)])

    # Attach probas
    test_df = test_df.copy()
    test_df["proba"] = np.nan
    proba_all = np.nan_to_num(test_df.loc[test_lab, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    test_df.loc[test_lab, "proba"] = model.predict_proba(
        pd.DataFrame(proba_all, columns=FEATURE_COLS_ALL))[:, 1]

    # ── Regime classification ─────────────────────────────────────────────────
    bbb    = test_df["BBB_20_2.0_2.0"].fillna(0)
    eth4h  = test_df["eth_ret_4h"].fillna(0)
    trending  = (bbb > bbb_thresh) & (eth4h > 0)
    reverting = ~trending

    test_trend = test_df[trending].copy()
    test_rev   = test_df[reverting].copy()

    detail_rows = []

    for label, exit_mode, tp_pct, trail_pct in exit_configs:
        tp_log    = np.log(1 + tp_pct / 100)    if tp_pct    is not None else None
        trail_log = np.log(1 + trail_pct / 100) if trail_pct is not None else None
        # touch_tp exits via limit sell → maker exit fee; fixed/market → taker (0.004)
        fee_exit = 0.0025 if exit_mode == "touch_tp" else 0.004

        for regime_name, regime_df in [("trending", test_trend),
                                        ("reverting", test_rev),
                                        ("all", test_df)]:
            if len(regime_df) == 0:
                continue
            _, sim = simulate(
                regime_df, horizon=horizon, threshold=THRESHOLD,
                exit_mode=exit_mode, tp_log=tp_log, trail_log=trail_log,
                max_trades_per_day=max_tpd, fee_pct=fee_pct,
                fee_pct_exit=fee_exit,
                fill_bars=fill_bars,
            )
            detail_rows.append({
                "fold_idx":    fold_idx,
                "test_start":  pd.Timestamp(test_start).date(),
                "test_end":    pd.Timestamp(test_end).date(),
                "regime":      regime_name,
                "exit_config": label,
                "n_trend":     int(trending.sum()),
                "n_rev":       int(reverting.sum()),
                **{k: sim.get(k, 0.0) for k in
                   ["n_trades", "mean_pnl_pct", "win_rate", "sharpe", "total_return_pct"]},
            })

    pct_trending = trending.mean()
    log = (f"  Fold {fold_idx+1:2d}: "
           f"trending={pct_trending:.1%}  pos_rate={pos_rate:.3f}")
    return {"fold_idx": fold_idx, "skipped": False,
            "detail_rows": detail_rows, "log": log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--bbb-thresh",   type=float, default=0.5)
    parser.add_argument("--fee-pct",      type=float, default=None)
    parser.add_argument("--fill-bars",    type=int,   default=3)
    parser.add_argument("--workers",      type=int,   default=4)
    parser.add_argument("--tag",          default="regime_exit")
    args = parser.parse_args()

    FEE_PCT    = args.fee_pct if args.fee_pct is not None else config.LGBM_FEE_PCT
    PARQUET    = config.PARQUET
    CUTOFF     = config.CUTOFF
    HORIZON    = config.HORIZON
    MAX_TPD    = config.MAX_TRADES_PER_DAY
    MAX_ROWS   = config.LGBM_MAX_TRAIN_ROWS
    RESULTS_DIR = config.RESULTS_DIR
    os.makedirs(RESULTS_DIR, exist_ok=True)

    lgb_n_jobs = max(1, (os.cpu_count() or 4) // args.workers)
    LGB_PARAMS = dict(
        objective="binary", metric="auc",
        n_estimators=config.LGBM_N_ESTIMATORS,
        learning_rate=config.LGBM_LEARNING_RATE,
        num_leaves=config.LGBM_NUM_LEAVES,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        n_jobs=lgb_n_jobs, verbose=-1,
    )

    sym_filter = ""
    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [l.strip() for l in f if l.strip()]
        sym_filter = "AND symbol IN (" + ", ".join(f"'{s}'" for s in syms) + ")"
        print(f"Symbols    : {len(syms)} from {args.symbols_file}")

    print("Reading timestamps...")
    ts_df = pd.read_parquet(PARQUET, columns=["timestamp", "symbol"])
    ts_df = ts_df[ts_df["timestamp"] >= CUTOFF]
    if args.symbols_file:
        ts_df = ts_df[ts_df["symbol"].isin(syms)]
    t_min, t_max = ts_df["timestamp"].min(), ts_df["timestamp"].max()
    del ts_df

    splitter = WalkForwardSplitter(train_days=config.LGBM_TRAIN_DAYS,
                                   test_days=config.LGBM_TEST_DAYS)
    folds = list(splitter.iter_dates(t_min, t_max))
    print(f"Folds      : {len(folds)}  ({t_min.date()} → {t_max.date()})")
    print(f"BBB thresh : {args.bbb_thresh}  fee={FEE_PCT}  fill_bars={args.fill_bars}\n")

    fold_args = [dict(
        fold_idx=i, train_start=tr_s, train_end=tr_e,
        test_start=te_s, test_end=te_e,
        parquet=PARQUET, lgb_params=LGB_PARAMS,
        sym_filter=sym_filter, horizon=HORIZON,
        max_tpd=MAX_TPD, fee_pct=FEE_PCT,
        fill_bars=args.fill_bars, max_rows=MAX_ROWS,
        bbb_thresh=args.bbb_thresh,
        exit_configs=EXIT_CONFIGS,
    ) for i, (tr_s, tr_e, te_s, te_e) in enumerate(folds)]

    all_detail = []
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_run_fold, fa): fa["fold_idx"] for fa in fold_args}
        for fut in as_completed(futures):
            res = fut.result()
            n_done += 1
            if res.get("skipped"):
                print(f"  Fold {res['fold_idx']+1:2d}: skipped")
            else:
                print(res["log"])
                all_detail.extend(res["detail_rows"])
            print(f"  [{n_done}/{len(folds)} folds done]")

    if not all_detail:
        print("No results.")
        sys.exit(1)

    detail_df = pd.DataFrame(all_detail)
    detail_path = os.path.join(RESULTS_DIR, f"{args.tag}_detail.csv")
    detail_df.to_csv(detail_path, index=False)

    # ── Summary: per (regime, exit_config) ───────────────────────────────────
    summary = (
        detail_df[detail_df["n_trades"] > 0]
        .groupby(["regime", "exit_config"])
        .agg(
            median_pnl   =("mean_pnl_pct",  "median"),
            median_wr    =("win_rate",       "median"),
            median_sharpe=("sharpe",         "median"),
            folds_pos    =("mean_pnl_pct",   lambda x: (x > 0).sum()),
            folds_active =("n_trades",       "count"),
            median_trades=("n_trades",       "median"),
        )
        .reset_index()
        .sort_values(["regime", "median_pnl"], ascending=[True, False])
    )

    summary_path = os.path.join(RESULTS_DIR, f"{args.tag}_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\n── Regime exit sweep complete {'─'*40}")
    for regime in ["trending", "reverting", "all"]:
        sub = summary[summary["regime"] == regime]
        if len(sub) == 0:
            continue
        print(f"\n{regime.upper()}:")
        print(sub[["exit_config", "median_pnl", "median_wr",
                   "median_sharpe", "folds_pos", "folds_active",
                   "median_trades"]].to_string(index=False))

    print(f"\nDetail  → {detail_path}")
    print(f"Summary → {summary_path}")
