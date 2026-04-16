"""
Walk-forward validation harness.

Splits a time-indexed DataFrame into sequential train/test folds.
Works on single-market or cross-sectional (multi-market) DataFrames —
splits are always time-based, applied uniformly across all symbols.

Typical usage:
    splitter = WalkForwardSplitter(train_days=120, test_days=30)
    for fold in splitter.split(df):
        model.fit(fold.X_train, fold.y_train)
        proba = model.predict_proba(fold.X_test)[:, 1]
        metrics = evaluate_fold(fold, proba)
        print(metrics)
"""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Fold:
    idx:         int
    train_df:    pd.DataFrame
    test_df:     pd.DataFrame
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp

    def get_xy(
        self,
        feature_cols: list[str],
        label_col:    str,
        drop_na:      bool = True,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """
        Return (X_train, y_train, X_test, y_test) ready for sklearn-style models.
        Rows with NaN labels are dropped. NaN features are kept — handle in model pipeline.
        """
        train = self.train_df[feature_cols + [label_col]].copy()
        test  = self.test_df[feature_cols  + [label_col]].copy()

        if drop_na:
            train = train.dropna(subset=[label_col])
            test  = test.dropna(subset=[label_col])

        X_train = train[feature_cols]
        y_train = train[label_col]
        X_test  = test[feature_cols]
        y_test  = test[label_col]

        return X_train, y_train, X_test, y_test


@dataclass
class FoldMetrics:
    fold_idx:    int
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp
    n_train:     int
    n_test:      int           # usable (non-NaN label) test rows

    # ML metrics (at chosen threshold)
    threshold:   float
    precision:   float         # of predicted entries, how many were actually good
    recall:      float         # of good bars, how many did we catch
    f1:          float
    signal_rate: float         # fraction of bars we entered

    # Trading metrics (net of fee + slippage)
    n_trades:       int
    total_pnl_pct:  float      # sum of net trade returns, as percentage
    mean_pnl_pct:   float      # average net return per trade, as percentage
    sharpe:         float      # annualised Sharpe of daily net PnL
    win_rate:       float      # fraction of trades that were profitable after cost


# ── Splitter ───────────────────────────────────────────────────────────────────

class WalkForwardSplitter:
    """
    Generates sequential train/test folds over a time-indexed DataFrame.

    Parameters
    ----------
    train_days : int
        Length of each training window.
    test_days : int
        Length of each test window. Test windows are non-overlapping and
        contiguous — together they cover the full out-of-sample period.
    gap_days : int
        Gap between train end and test start. Avoids leakage from any features
        or labels that look forward (e.g. a label computed at the last training
        bar uses `horizon` future bars that overlap with the test window).
        Set to at least ceil(horizon_bars / 1440) days.
    mode : str
        "rolling"   — training window slides forward (fixed size).
        "expanding" — training window grows from the start.
        Rolling is preferred: old market regimes are often irrelevant and can
        hurt generalisation.
    """

    def __init__(
        self,
        train_days: int = 120,
        test_days:  int = 30,
        gap_days:   int = 1,
        mode:       str = "rolling",
    ):
        assert mode in ("rolling", "expanding"), "mode must be 'rolling' or 'expanding'"
        self.train_days = train_days
        self.test_days  = test_days
        self.gap_days   = gap_days
        self.mode       = mode

    def iter_dates(
        self, t_min: pd.Timestamp, t_max: pd.Timestamp
    ) -> Iterator[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """
        Yield (train_start, train_end, test_start, test_end) tuples.

        Needs only the dataset's min/max timestamps — no DataFrame required.
        Use this with read_parquet_fold() to avoid loading the full dataset.
        """
        train_td = pd.Timedelta(days=self.train_days)
        test_td  = pd.Timedelta(days=self.test_days)
        gap_td   = pd.Timedelta(days=self.gap_days)

        test_start = t_min + train_td + gap_td
        while test_start < t_max:
            test_end  = test_start + test_td
            train_end = test_start - gap_td
            train_start = train_end - train_td if self.mode == "rolling" else t_min
            yield train_start, train_end, test_start, test_end
            test_start += test_td

    def n_folds_from_dates(self, t_min: pd.Timestamp, t_max: pd.Timestamp) -> int:
        return sum(1 for _ in self.iter_dates(t_min, t_max))

    def split(self, df: pd.DataFrame) -> Iterator[Fold]:
        """
        Yield Fold objects in chronological order.

        df must have a timezone-aware 'timestamp' column.
        For large datasets prefer iter_dates() + read_parquet_fold() to avoid
        copying the full DataFrame for each fold.
        """
        assert "timestamp" in df.columns, "DataFrame must have a 'timestamp' column"

        t_min = df["timestamp"].min()
        t_max = df["timestamp"].max()

        for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(
            self.iter_dates(t_min, t_max)
        ):
            train_mask = (df["timestamp"] >= train_start) & (df["timestamp"] < train_end)
            test_mask  = (df["timestamp"] >= test_start)  & (df["timestamp"] < test_end)

            train_df = df[train_mask].copy()
            test_df  = df[test_mask].copy()

            if len(train_df) > 0 and len(test_df) > 0:
                yield Fold(
                    idx=fold_idx,
                    train_df=train_df,
                    test_df=test_df,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                )

    def n_folds(self, df: pd.DataFrame) -> int:
        t_min = df["timestamp"].min()
        t_max = df["timestamp"].max()
        return self.n_folds_from_dates(t_min, t_max)


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate_fold(
    fold:           Fold,
    proba:          np.ndarray,    # predicted P(class=1) for every row in test_df
    label_col:      str,
    fwd_return_col: str,           # raw forward log-return (before fee comparison)
    threshold:      float = 0.5,
    fee_rt_log:     float = np.log(1 + 0.008),
    slippage_col:   str | None = None,  # per-bar total slippage (log), or None for zero
) -> FoldMetrics:
    """
    Compute ML and trading metrics for one fold.

    Parameters
    ----------
    proba : np.ndarray
        Model output — probability of "enter" signal, aligned to fold.test_df rows.
    label_col : str
        Binary label column (0/1, NaN for masked rows).
    fwd_return_col : str
        Raw forward log-return column (not thresholded). Used to compute actual PnL
        for trades the model enters.
    threshold : float
        Confidence cutoff above which the model enters a trade.
    fee_rt_log : float
        Round-trip fee in log-return units. Default: log(1.008) ≈ Kraken taker × 2.
    slippage_col : str or None
        Per-bar slippage estimate (log units). If None, only fees are deducted.
    """
    test = fold.test_df.copy()
    test["_proba"] = proba
    test["_pred"]  = (test["_proba"] >= threshold).astype(int)

    # Only evaluate on rows with valid labels
    valid = test[test[label_col].notna()].copy()
    y_true = valid[label_col].values
    y_pred = valid["_pred"].values

    # ── ML metrics ─────────────────────────────────────────────────────────────
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision   = tp / (tp + fp + 1e-9)
    recall      = tp / (tp + fn + 1e-9)
    f1          = 2 * precision * recall / (precision + recall + 1e-9)
    signal_rate = float(y_pred.mean())

    # ── Trading simulation ─────────────────────────────────────────────────────
    entered = valid[valid["_pred"] == 1].copy()

    if slippage_col and slippage_col in entered.columns:
        cost = fee_rt_log + entered[slippage_col].fillna(0)
    else:
        cost = fee_rt_log

    net_returns = entered[fwd_return_col] - cost   # log-return net of fees + slippage

    n_trades    = len(net_returns)
    total_pnl   = float(net_returns.sum())
    mean_pnl    = float(net_returns.mean()) if n_trades > 0 else 0.0
    win_rate    = float((net_returns > 0).mean()) if n_trades > 0 else 0.0

    # Annualised Sharpe from daily PnL
    # Sum net returns within each calendar day, then compute mean/std
    sharpe = 0.0
    if n_trades > 1 and "timestamp" in entered.columns:
        daily = (
            net_returns
            .set_axis(pd.DatetimeIndex(entered["timestamp"]))
            .resample("D")
            .sum()
        )
        if daily.std() > 0:
            sharpe = float((daily.mean() / daily.std()) * np.sqrt(365))

    return FoldMetrics(
        fold_idx=fold.idx,
        test_start=fold.test_start,
        test_end=fold.test_end,
        n_train=len(fold.train_df),
        n_test=len(valid),
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        signal_rate=signal_rate,
        n_trades=n_trades,
        total_pnl_pct=total_pnl * 100,
        mean_pnl_pct=mean_pnl * 100,
        sharpe=sharpe,
        win_rate=win_rate,
    )


def summarize(metrics: list[FoldMetrics]) -> pd.DataFrame:
    """
    Aggregate FoldMetrics across all folds into a summary DataFrame.
    Prints a concise table and returns the full per-fold frame.
    """
    rows = [
        {
            "fold":         m.fold_idx,
            "test_start":   m.test_start.date(),
            "test_end":     m.test_end.date(),
            "n_train":      m.n_train,
            "n_test":       m.n_test,
            "threshold":    m.threshold,
            "precision":    round(m.precision, 3),
            "recall":       round(m.recall, 3),
            "f1":           round(m.f1, 3),
            "signal_rate":  round(m.signal_rate, 3),
            "n_trades":     m.n_trades,
            "total_pnl_%":  round(m.total_pnl_pct, 2),
            "mean_pnl_%":   round(m.mean_pnl_pct, 4),
            "sharpe":       round(m.sharpe, 2),
            "win_rate":     round(m.win_rate, 3),
        }
        for m in metrics
    ]
    df = pd.DataFrame(rows)

    print("\n── Walk-Forward Summary ─────────────────────────────────")
    print(df.to_string(index=False))
    print("\n── Aggregates ───────────────────────────────────────────")
    num_cols = ["precision", "recall", "f1", "signal_rate",
                "total_pnl_%", "mean_pnl_%", "sharpe", "win_rate"]
    print(df[num_cols].mean().round(3).to_string())

    return df
