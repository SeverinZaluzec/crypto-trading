"""
Two-model walk-forward sweep.

Model 1 — fill predictor  : trained on fill_label
    Predicts P(low[n+1..n+fill_bars] <= close[n] * (1 - dip_pct))
    i.e. "will the limit order fill within the next few bars?"

Model 2 — direction predictor : trained on label_dz
    Predicts P(close[n+horizon] > close[n])
    i.e. "will price be up at exit?"

Entry condition: fill_proba >= fill_thresh AND dir_proba >= dir_thresh

The intuition: fill probability is learnable from ATR/volatility features,
direction is learnable from BBB/EMA/MACD. If they are sufficiently
independent, combining them should raise precision above either alone.

Usage:
    python two_model_sweep.py --symbols-file data/profitable_symbols.txt
    python two_model_sweep.py --symbols-file data/profitable_symbols.txt --dir-thresh 0.65 --fill-thresh 0.55
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from walk_forward import WalkForwardSplitter
from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL, FWD_RETURN_COL
from simulator import simulate, sweep_threshold
import config

THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]


def _train(X_tr, y_tr, X_val, y_val, lgb_params: dict) -> lgb.LGBMClassifier:
    pos_rate = float(y_tr.mean())
    scale_pw = (1 - pos_rate) / (pos_rate + 1e-9)
    m = lgb.LGBMClassifier(**lgb_params, scale_pos_weight=scale_pw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(20, verbose=False),
                         lgb.log_evaluation(-1)])
    return m


def _run_fold(args: dict) -> dict:
    import pandas as pd, numpy as np, duckdb, lightgbm as lgb, warnings
    warnings.filterwarnings("ignore")
    from sklearn.metrics import roc_auc_score
    from simulator import sweep_threshold
    from data_loader import FEATURE_COLS_ALL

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

    needed = list(dict.fromkeys(
        FEATURE_COLS_ALL + ["label_dz", "fill_label", FWD_RETURN_COL,
                            "timestamp", "symbol", "close", "high", "low", "spread_mean"]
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

    # ── Train Model 1 — fill predictor ────────────────────────────────────────
    fill_mask = train_df["fill_label"].notna()
    X_tr_fill = np.nan_to_num(train_df.loc[fill_mask, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr_fill = train_df.loc[fill_mask, "fill_label"].values.astype(int)

    dir_mask  = train_df["label_dz"].notna()
    X_tr_dir  = np.nan_to_num(train_df.loc[dir_mask, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_tr_dir  = train_df.loc[dir_mask, "label_dz"].values.astype(int)

    # Test labelled rows for eval sets
    test_fill_mask = test_df["fill_label"].notna()
    test_dir_mask  = test_df["label_dz"].notna()
    X_te_fill = np.nan_to_num(test_df.loc[test_fill_mask, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_te_fill = test_df.loc[test_fill_mask, "fill_label"].values.astype(int)
    X_te_dir  = np.nan_to_num(test_df.loc[test_dir_mask,  FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    y_te_dir  = test_df.loc[test_dir_mask,  "label_dz"].values.astype(int)

    if len(X_tr_fill) < 50 or len(X_tr_dir) < 50:
        return {"fold_idx": fold_idx, "skipped": True}

    fill_model = _train(X_tr_fill, y_tr_fill, X_te_fill, y_te_fill, lgb_params)
    dir_model  = _train(X_tr_dir,  y_tr_dir,  X_te_dir,  y_te_dir,  lgb_params)

    # ── AUC on test ───────────────────────────────────────────────────────────
    fill_proba_te = fill_model.predict_proba(pd.DataFrame(X_te_fill, columns=FEATURE_COLS_ALL))[:, 1]
    dir_proba_te  = dir_model.predict_proba( pd.DataFrame(X_te_dir,  columns=FEATURE_COLS_ALL))[:, 1]
    fill_auc = roc_auc_score(y_te_fill, fill_proba_te) if len(np.unique(y_te_fill)) > 1 else 0.5
    dir_auc  = roc_auc_score(y_te_dir,  dir_proba_te)  if len(np.unique(y_te_dir))  > 1 else 0.5

    # ── Attach probas to full test_df ─────────────────────────────────────────
    test_df["fill_proba"] = np.nan
    test_df["dir_proba"]  = np.nan

    fill_all = np.nan_to_num(test_df.loc[test_fill_mask, FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    dir_all  = np.nan_to_num(test_df.loc[test_dir_mask,  FEATURE_COLS_ALL].values.astype(np.float32), nan=0.0)
    test_df.loc[test_fill_mask, "fill_proba"] = fill_model.predict_proba(pd.DataFrame(fill_all, columns=FEATURE_COLS_ALL))[:, 1]
    test_df.loc[test_dir_mask,  "dir_proba"]  = dir_model.predict_proba( pd.DataFrame(dir_all,  columns=FEATURE_COLS_ALL))[:, 1]

    # ── Sweep combined thresholds ─────────────────────────────────────────────
    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    detail_rows = []

    for fill_t in thresholds:
        for dir_t in thresholds:
            # Combined signal: both models must fire
            test_df["proba"] = np.where(
                (test_df["fill_proba"] >= fill_t) & (test_df["dir_proba"] >= dir_t),
                # Use the product as combined score so sweep_threshold's own
                # threshold of 0 will pass everything we've pre-filtered
                test_df["dir_proba"],
                np.nan,
            )
            # Simulate with fixed threshold=0 — signal is already filtered above
            _, sim = simulate(test_df, horizon=horizon, threshold=0.0,
                              max_trades_per_day=max_tpd, fee_pct=fee_pct,
                              exit_mode="limit_entry", fill_bars=fill_bars)
            detail_rows.append({
                "fold_idx":    fold_idx,
                "train_start": pd.Timestamp(train_start).date(),
                "train_end":   pd.Timestamp(train_end).date(),
                "test_start":  pd.Timestamp(test_start).date(),
                "test_end":    pd.Timestamp(test_end).date(),
                "fill_auc":    fill_auc,
                "dir_auc":     dir_auc,
                "fill_thresh": fill_t,
                "dir_thresh":  dir_t,
                "n_trades":    sim.get("n_trades", 0),
                "mean_pnl_pct": sim.get("mean_pnl_pct", 0.0),
                "win_rate":    sim.get("win_rate", 0.0),
                "sharpe":      sim.get("sharpe", 0.0),
                "total_return_pct": sim.get("total_return_pct", 0.0),
            })

    log = (f"  Fold {fold_idx+1:2d}: fill_auc={fill_auc:.4f}  dir_auc={dir_auc:.4f}  "
           f"fill_pos={y_tr_fill.mean():.3f}  dir_pos={y_tr_dir.mean():.3f}")

    return {"fold_idx": fold_idx, "skipped": False,
            "detail_rows": detail_rows, "log": log}


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed

    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--fee-pct",      type=float, default=None)
    parser.add_argument("--fill-bars",    type=int,   default=3)
    parser.add_argument("--workers",      type=int,   default=4)
    parser.add_argument("--tag",          default="two_model")
    args = parser.parse_args()

    FEE_PCT    = args.fee_pct if args.fee_pct is not None else config.LGBM_FEE_PCT
    FILL_BARS  = args.fill_bars
    PARQUET    = config.PARQUET
    CUTOFF     = config.CUTOFF
    HORIZON    = config.HORIZON
    MAX_TPD    = config.MAX_TRADES_PER_DAY
    MAX_ROWS   = config.LGBM_MAX_TRAIN_ROWS
    TAG        = args.tag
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

    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [l.strip() for l in f if l.strip()]
        sym_filter = "AND symbol IN (" + ", ".join(f"'{s}'" for s in syms) + ")"
        print(f"Symbols    : {len(syms)} from {args.symbols_file}")
    else:
        sym_filter = ""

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
    print(f"Total folds: {len(folds)}  ({t_min.date()} → {t_max.date()})")
    print(f"Fee        : {FEE_PCT}  fill_bars={FILL_BARS}  workers={args.workers}\n")

    fold_args = [dict(
        fold_idx=i, train_start=tr_s, train_end=tr_e,
        test_start=te_s, test_end=te_e,
        parquet=PARQUET, lgb_params=LGB_PARAMS,
        sym_filter=sym_filter, horizon=HORIZON,
        max_tpd=MAX_TPD, fee_pct=FEE_PCT,
        fill_bars=FILL_BARS, max_rows=MAX_ROWS,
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
    detail_path = os.path.join(RESULTS_DIR, f"two_model_{TAG}_detail.csv")
    detail_df.to_csv(detail_path, index=False)

    # ── Summary: best (fill_thresh, dir_thresh) pair across all folds ─────────
    combo_stats = (
        detail_df.groupby(["fill_thresh", "dir_thresh"])
        .agg(
            median_pnl   =("mean_pnl_pct",    "median"),
            mean_pnl     =("mean_pnl_pct",    "mean"),
            median_wr    =("win_rate",         "median"),
            folds_pos    =("mean_pnl_pct",     lambda x: (x > 0).sum()),
            folds_active =("n_trades",         lambda x: (x > 0).sum()),
            median_trades=("n_trades",         "median"),
            median_sharpe=("sharpe",           "median"),
        )
        .reset_index()
        .sort_values("median_pnl", ascending=False)
    )

    summary_path = os.path.join(RESULTS_DIR, f"two_model_{TAG}_summary.csv")
    combo_stats.to_csv(summary_path, index=False)

    print(f"\n── Two-model sweep complete {'─'*40}")
    print(combo_stats.head(15).to_string(index=False))

    best = combo_stats.iloc[0]
    print(f"\nBest combo: fill_thresh={best['fill_thresh']}  dir_thresh={best['dir_thresh']}")
    print(f"  median_pnl={best['median_pnl']:+.3f}%  median_wr={best['median_wr']:.1%}  "
          f"folds_pos={int(best['folds_pos'])}/{len(folds)}  "
          f"median_trades={best['median_trades']:.0f}")
    print(f"\nDetail  → {detail_path}")
    print(f"Summary → {summary_path}")

    # Compare to single-model at 0.75
    single = detail_df[
        (detail_df["fill_thresh"] == 0.40) &
        (detail_df["dir_thresh"]  == 0.75)
    ]
    print(f"\nBaseline (fill>=0.40, dir>=0.75 ≈ single model at 0.75):")
    print(f"  median_pnl={single['mean_pnl_pct'].median():+.3f}%  "
          f"folds_pos={(single['mean_pnl_pct'] > 0).sum()}/{len(folds)}")
