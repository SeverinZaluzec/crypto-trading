"""
TCN walk-forward sweep.

Feeds the last SEQ_LEN bars of FEATURE_COLS_ALL as a sequence into the TCN,
then evaluates trading performance with the same simulator as lgbm_sweep.

Key difference from lgbm_sweep: each sample is a (seq_len, n_features) window
rather than a single bar. This lets the model learn temporal patterns (e.g.
BBB compressing over 10 bars) that single-bar features can't capture.

Usage:
    python tcn_sweep.py --symbols-file data/profitable_symbols.txt
    python tcn_sweep.py --symbols-file data/profitable_symbols.txt --seq-len 30
    python tcn_sweep.py --symbols-file data/profitable_symbols.txt --exit-mode fixed
"""

import os, sys, warnings, argparse, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import duckdb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from walk_forward import WalkForwardSplitter
from data_loader import FEATURE_COLS_ALL
from dataset import LABEL_COL, FWD_RETURN_COL
from simulator import sweep_threshold
from tcn import TCN
import config

# ── Hyperparameters ────────────────────────────────────────────────────────────

SEQ_LEN    = 60       # bars of history per sample (1 hour)
BATCH_SIZE = 512
EPOCHS     = 50
LR         = 1e-3
DROPOUT    = 0.15
PATIENCE   = 8        # early stopping patience in epochs
MAX_TRAIN  = 120_000  # max training sequences per fold
VAL_DAYS   = 14       # last N days of training window used for val / early stopping
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


# ── Sequence builder ───────────────────────────────────────────────────────────

def build_sequences(df: pd.DataFrame, feature_cols: list, seq_len: int):
    """
    Build overlapping windows from a multi-symbol DataFrame.

    Groups by symbol, sorts by timestamp, then slides a window of seq_len bars.
    Only produces a sequence when the TARGET bar (last in window) has a
    non-NaN label_dz — unlabeled bars inside the window are fine.

    Returns
    -------
    X   : (N, seq_len, n_features)  float32
    y   : (N,)                      int64
    ts  : (N,)                      datetime64  — timestamp of target bar
    sym : (N,)                      str
    """
    all_X, all_y, all_ts, all_sym = [], [], [], []

    for sym, g in df.groupby("symbol", sort=False):
        g     = g.sort_values("timestamp").reset_index(drop=True)
        feats = np.nan_to_num(g[feature_cols].values.astype(np.float32), nan=0.0)
        lbls  = g[LABEL_COL].values
        ts    = g["timestamp"].values

        for i in range(seq_len - 1, len(g)):
            lbl = float(lbls[i])
            if np.isnan(lbl):
                continue
            all_X.append(feats[i - seq_len + 1 : i + 1])
            all_y.append(int(lbl))
            all_ts.append(ts[i])
            all_sym.append(sym)

    if not all_X:
        return None, None, None, None

    return (
        np.array(all_X, dtype=np.float32),
        np.array(all_y, dtype=np.int64),
        np.array(all_ts),
        np.array(all_sym),
    )


# ── Training ───────────────────────────────────────────────────────────────────

def train_tcn(X_tr, y_tr, X_val, y_val, pos_weight: float) -> tuple:
    """Train TCN with early stopping on val AUC. Returns (model, best_val_auc)."""
    n_features = X_tr.shape[2]
    seq_len    = X_tr.shape[1]

    model     = TCN(in_channels=n_features, seq_len=seq_len, dropout=DROPOUT).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    tr_dl  = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(DEVICE == "cuda"),
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_val)),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE == "cuda"),
    )

    best_auc   = 0.0
    best_state = None
    patience   = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        logits_list = []
        with torch.no_grad():
            for (xb,) in val_dl:
                logits_list.append(model(xb.to(DEVICE)).cpu())
        val_proba = torch.sigmoid(torch.cat(logits_list)).numpy()

        if len(np.unique(y_val)) > 1:
            auc = roc_auc_score(y_val, val_proba)
        else:
            auc = 0.5

        if auc > best_auc:
            best_auc   = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience   = PATIENCE
        else:
            patience  -= 1
            if patience <= 0:
                break

    model.load_state_dict(best_state)
    return model, best_auc


def get_probas(model: TCN, X: np.ndarray) -> np.ndarray:
    model.eval()
    dl = DataLoader(TensorDataset(torch.from_numpy(X)),
                    batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for (xb,) in dl:
            out.append(torch.sigmoid(model(xb.to(DEVICE))).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len",      type=int,   default=SEQ_LEN)
    parser.add_argument("--tag",          default=None)
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--fee-pct",      type=float, default=None)
    parser.add_argument("--fill-bars",    type=int,   default=3)
    parser.add_argument("--exit-mode",    default="limit_entry",
                        choices=["fixed", "limit_entry"])
    args = parser.parse_args()

    SEQ_LEN_   = args.seq_len
    FEE_PCT    = args.fee_pct if args.fee_pct is not None else config.LGBM_FEE_PCT
    EXIT_MODE  = args.exit_mode
    FILL_BARS_ = args.fill_bars
    PARQUET    = config.PARQUET
    CUTOFF     = config.CUTOFF
    HORIZON    = config.HORIZON
    MAX_TPD    = config.MAX_TRADES_PER_DAY
    TAG        = args.tag or f"tcn_seq{SEQ_LEN_}"
    RESULTS_DIR = config.RESULTS_DIR
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Device            : {DEVICE}")
    print(f"Seq len           : {SEQ_LEN_} bars")
    print(f"Exit mode         : {EXIT_MODE}  fill_bars={FILL_BARS_}  fee={FEE_PCT}")
    print(f"Tag               : {TAG}")

    # ── Symbols ───────────────────────────────────────────────────────────────
    if args.symbols_file:
        with open(args.symbols_file) as f:
            top_symbols = [l.strip() for l in f if l.strip()]
        print(f"Symbols           : {len(top_symbols)} from {args.symbols_file}")
    else:
        top_symbols = None

    sym_filter = ""
    if top_symbols:
        sym_list   = ", ".join(f"'{s}'" for s in top_symbols)
        sym_filter = f"AND symbol IN ({sym_list})"

    # ── Fold schedule ─────────────────────────────────────────────────────────
    print("Reading timestamps for fold schedule...")
    ts_df = pd.read_parquet(PARQUET, columns=["timestamp", "symbol"])
    ts_df = ts_df[ts_df["timestamp"] >= CUTOFF]
    if top_symbols:
        ts_df = ts_df[ts_df["symbol"].isin(top_symbols)]
    t_min, t_max = ts_df["timestamp"].min(), ts_df["timestamp"].max()
    del ts_df

    splitter = WalkForwardSplitter(
        train_days=config.LGBM_TRAIN_DAYS,
        test_days=config.LGBM_TEST_DAYS,
    )
    folds = list(splitter.iter_dates(t_min, t_max))
    print(f"Total folds       : {len(folds)}  ({t_min.date()} → {t_max.date()})\n")

    needed_cols = list(dict.fromkeys(
        FEATURE_COLS_ALL + [LABEL_COL, FWD_RETURN_COL,
                            "timestamp", "symbol", "close", "high", "low", "spread_mean"]
    ))
    col_sql = ", ".join(f'"{c}"' for c in needed_cols)

    detail_rows = []

    for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(folds):
        t0 = time.time()

        # ── Load training data (ALL bars — need contiguous windows) ──────────
        train_raw = duckdb.query(f"""
            SELECT {col_sql} FROM read_parquet('{PARQUET}')
            WHERE timestamp >= '{train_start}' AND timestamp < '{train_end}'
            {sym_filter}
        """).df()
        train_raw["timestamp"] = pd.to_datetime(train_raw["timestamp"])

        # ── Load test data + SEQ_LEN context bars before test window ─────────
        context_start = pd.Timestamp(test_start) - pd.Timedelta(minutes=SEQ_LEN_)
        test_raw = duckdb.query(f"""
            SELECT {col_sql} FROM read_parquet('{PARQUET}')
            WHERE timestamp >= '{context_start}' AND timestamp < '{test_end}'
            {sym_filter}
        """).df()
        test_raw["timestamp"] = pd.to_datetime(test_raw["timestamp"])

        if len(train_raw) == 0 or len(test_raw) == 0:
            print(f"  Fold {fold_idx+1:2d}: skipped — empty")
            continue

        # ── Split train into tr / val on last VAL_DAYS ────────────────────────
        val_cutoff = pd.Timestamp(train_end) - pd.Timedelta(days=VAL_DAYS)
        tr_df  = train_raw[train_raw["timestamp"] <  val_cutoff]
        val_df = train_raw[train_raw["timestamp"] >= val_cutoff]

        X_tr,  y_tr,  _, _  = build_sequences(tr_df,  FEATURE_COLS_ALL, SEQ_LEN_)
        X_val, y_val, _, _  = build_sequences(val_df, FEATURE_COLS_ALL, SEQ_LEN_)

        if X_tr is None or X_val is None or len(X_tr) < 100 or len(X_val) < 20:
            print(f"  Fold {fold_idx+1:2d}: skipped — insufficient sequence data "
                  f"(tr={0 if X_tr is None else len(X_tr)}, "
                  f"val={0 if X_val is None else len(X_val)})")
            continue

        # Sample train sequences if over limit
        if len(X_tr) > MAX_TRAIN:
            idx   = np.random.default_rng(42).choice(len(X_tr), MAX_TRAIN, replace=False)
            X_tr  = X_tr[idx]
            y_tr  = y_tr[idx]

        pos_rate   = float(y_tr.mean())
        pos_weight = (1 - pos_rate) / (pos_rate + 1e-9)

        # ── Train ─────────────────────────────────────────────────────────────
        model, val_auc = train_tcn(X_tr, y_tr, X_val, y_val, pos_weight)

        # ── Build test sequences and get probas ───────────────────────────────
        X_test, y_test, test_ts, test_sym = build_sequences(
            test_raw, FEATURE_COLS_ALL, SEQ_LEN_
        )
        if X_test is None or len(X_test) == 0:
            print(f"  Fold {fold_idx+1:2d}: skipped — no test sequences")
            continue

        test_proba = get_probas(model, X_test)
        test_auc   = (roc_auc_score(y_test, test_proba)
                      if len(np.unique(y_test)) > 1 else 0.5)

        # Attach probas to actual test window rows via (timestamp, symbol) merge
        proba_df = pd.DataFrame({
            "timestamp": pd.to_datetime(test_ts),
            "symbol":    test_sym,
            "proba":     test_proba,
        })
        test_window = test_raw[test_raw["timestamp"] >= pd.Timestamp(test_start)].copy()
        test_window = test_window.merge(proba_df, on=["timestamp", "symbol"], how="left")

        # ── Threshold sweep ───────────────────────────────────────────────────
        sweep = sweep_threshold(
            test_window, horizon=HORIZON,
            exit_mode=EXIT_MODE,
            fill_bars=FILL_BARS_,
            max_trades_per_day=MAX_TPD,
            fee_pct=FEE_PCT,
        )
        best = sweep.loc[sweep["mean_pnl_pct"].idxmax()]

        elapsed = time.time() - t0
        print(
            f"  Fold {fold_idx+1:2d}: val_auc={val_auc:.4f}  test_auc={test_auc:.4f}  "
            f"pos_rate={pos_rate:.3f}  "
            f"best_thresh={best['threshold']:.2f}  "
            f"mean_pnl={best['mean_pnl_pct']:+.3f}%  "
            f"wr={best['win_rate']:.1%}  "
            f"n={int(best['n_trades'])}  "
            f"({elapsed:.0f}s)"
        )

        for _, row in sweep.iterrows():
            detail_rows.append({
                "fold_idx":    fold_idx,
                "train_start": pd.Timestamp(train_start).date(),
                "train_end":   pd.Timestamp(train_end).date(),
                "test_start":  pd.Timestamp(test_start).date(),
                "test_end":    pd.Timestamp(test_end).date(),
                "pos_rate":    pos_rate,
                "val_auc":     val_auc,
                "test_auc":    test_auc,
                **row.to_dict(),
            })

    if not detail_rows:
        print("No results.")
        sys.exit(1)

    # ── Save & summarise ──────────────────────────────────────────────────────
    detail_df   = pd.DataFrame(detail_rows)
    detail_path = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_fold_results.csv")
    detail_df.to_csv(detail_path, index=False)

    best_per_fold = (
        detail_df.sort_values("mean_pnl_pct", ascending=False)
        .groupby("fold_idx", sort=True).first().reset_index()
    )
    summary_path = os.path.join(RESULTS_DIR, f"lgbm_{TAG}_summary.csv")
    best_per_fold.to_csv(summary_path, index=False)

    display_cols = ["fold_idx", "test_start", "test_end",
                    "val_auc", "test_auc", "threshold",
                    "mean_pnl_pct", "sharpe", "win_rate", "n_trades"]
    print(f"\n── TCN sweep complete {'─'*50}")
    print(best_per_fold[[c for c in display_cols if c in best_per_fold.columns]].to_string(index=False))

    active = best_per_fold[best_per_fold["n_trades"] > 0]
    print(f"\nMedian mean_pnl_pct : {best_per_fold['mean_pnl_pct'].median():+.3f}%")
    print(f"Folds with trades   : {len(active)}/{len(best_per_fold)}")
    print(f"Folds mean_pnl > 0  : {(active['mean_pnl_pct'] > 0).sum()}/{len(active)}")
    print(f"Median val AUC      : {best_per_fold['val_auc'].median():.4f}")
    print(f"Median test AUC     : {best_per_fold['test_auc'].median():.4f}")
    print(f"\nDetail  → {detail_path}")
    print(f"Summary → {summary_path}")
