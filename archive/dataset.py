"""
Cross-sectional dataset builder.

Loads all available markets, computes gap-aware forward returns and binary
labels, and stacks into a single DataFrame ready for walk-forward training.

Typical usage:
    from dataset import build_dataset, LABEL_COL, FWD_RETURN_COL
    from data_loader import FEATURE_COLS_ALL

    df = build_dataset(horizon=30)
    # df has columns: timestamp, OHLCV, features, label, fwd_return_30, symbol, segment, ...
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm

import numpy as np
import pandas as pd

from data_loader import (
    FEATURE_COLS_ALL,
    FEATURE_COLS_CROSS,
    FEATURE_COLS_MICRO,
    available_markets,
    load_market,
)

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

# Kraken taker fee, round-trip (0.40% × 2 sides), in log-return units
FEE_RT_LOG = np.log(1 + 0.008)

LABEL_COL      = "label"            # binary: 1 = enter, 0 = skip, NaN = masked
LABEL_DZ_COL   = "label_dz"         # dead-zone label: NaN for ambiguous near-threshold bars
FWD_RETURN_COL = "fwd_return"       # raw log-return over horizon bars (used for PnL sim)
SLIPPAGE_COL   = "slippage_pct"     # per-bar slippage estimate (spread/2 / close), log units

# Columns to keep after processing — everything else is an intermediate and gets dropped
# inside the worker before pickling back to the main process.
_KEEP_COLS = (
    ["timestamp", "symbol", "segment", "no_trade", "open", "high", "low", "close"]
    + FEATURE_COLS_ALL
    + [LABEL_COL, LABEL_DZ_COL, FWD_RETURN_COL, SLIPPAGE_COL]
)


# ── Label computation ──────────────────────────────────────────────────────────

def _add_labels(
    df:          pd.DataFrame,
    horizon:     int,
    fee_rt_log:  float,
) -> pd.DataFrame:
    """
    Add forward return and both label variants to a single-market DataFrame.

    Forward returns are computed within each (symbol, segment) pair so they
    never cross gap boundaries. The last `horizon` rows of every segment get
    NaN (no future data within the segment) and are masked from labels.

    Two label columns are always written:
      label    — standard binary: 1 if fwd_return > fee, 0 otherwise
      label_dz — dead-zone:  1 if fwd_return > 2x fee (~+1.6%)
                             0 if fwd_return < -1x fee (~-0.8%)
                             NaN for ambiguous bars in between
    Use LABEL_COL or LABEL_DZ_COL in lgbm_sweep.py to pick which to train on.
    """
    df = df.copy()

    parts = []
    for _, seg in df.groupby(["symbol", "segment"], sort=False):
        seg = seg.copy()
        seg[FWD_RETURN_COL] = np.log(seg["close"].shift(-horizon) / seg["close"])
        parts.append(seg)

    df = pd.concat(parts).sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    # Standard label
    df[LABEL_COL] = (df[FWD_RETURN_COL] > fee_rt_log).astype(float)

    # Dead-zone label
    win_thresh  =  2.0 * fee_rt_log   # clear win:  ~+1.6%
    loss_thresh = -1.0 * fee_rt_log   # clear loss: ~-0.8%
    df[LABEL_DZ_COL] = np.nan
    df.loc[df[FWD_RETURN_COL] >  win_thresh,  LABEL_DZ_COL] = 1.0
    df.loc[df[FWD_RETURN_COL] <= loss_thresh, LABEL_DZ_COL] = 0.0

    # Mask both: no future data, or no real trade at this bar
    mask = df[FWD_RETURN_COL].isna() | df["no_trade"]
    df.loc[mask, LABEL_COL]    = np.nan
    df.loc[mask, LABEL_DZ_COL] = np.nan

    return df


# ── Touch label ────────────────────────────────────────────────────────────────

def _add_touch_labels(
    df:         pd.DataFrame,
    horizon:    int,
    fee_rt_log: float,
) -> pd.DataFrame:
    """
    Touch label: 1 if price ever exceeds the fee hurdle at any point within
    the next `horizon` bars, not just at exactly bar `horizon`.

    fwd_return  = log(close[t+horizon] / close[t])  — fixed-horizon return for simulation
    touch_high  = rolling max of close over the next horizon bars
    label       = 1 if log(touch_high / close[t]) > fee_rt_log

    Computed per (symbol, segment) so rolling windows never cross gap boundaries.
    """
    df = df.copy()
    parts = []

    for _, seg in df.groupby(["symbol", "segment"], sort=False):
        seg = seg.copy()
        close = seg["close"]

        # Fixed-horizon return kept for simulation realism
        seg[FWD_RETURN_COL] = np.log(close.shift(-horizon) / close)

        # Rolling max of the *next* horizon bars: max(close[i+1:i+horizon+1])
        # Reverse trick gives forward max including bar i; shift(-1) moves window one step ahead
        rolling_max = close[::-1].rolling(window=horizon, min_periods=horizon).max()[::-1].shift(-1)
        touch_return = np.log(rolling_max / close)

        seg[LABEL_COL] = (touch_return > fee_rt_log).astype(float)
        # Mask: last `horizon` rows have no full window, or no real trade
        seg.loc[seg[FWD_RETURN_COL].isna(), LABEL_COL] = np.nan
        seg.loc[seg["no_trade"],            LABEL_COL] = np.nan

        parts.append(seg)

    return pd.concat(parts).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


# ── EMA segment label ──────────────────────────────────────────────────────────

def _add_ema_segment_labels(
    df:         pd.DataFrame,
    ema_period: int,
    fee_rt_log: float,
) -> pd.DataFrame:
    """
    Variable-horizon label based on EMA turning points.

    For each bar t, the label asks: "if I enter here, does price reach
    the next EMA local maximum for a return above the fee hurdle?"

    fwd_return = log(close[next_ema_peak] / close[t])
    label      = 1 if fwd_return > fee_rt_log, else 0
    label      = NaN if no next peak exists in this segment, or no_trade=True

    Computed per (symbol, segment) so EMA never crosses gap boundaries.
    """
    df = df.copy()
    parts = []

    for _, seg in df.groupby(["symbol", "segment"], sort=False):
        seg = seg.copy().reset_index(drop=True)
        close = seg["close"].values.astype(float)
        n = len(close)

        # EMA and slope sign
        ema    = seg["close"].ewm(span=ema_period, adjust=False).mean()
        slope  = ema.diff()
        sign   = np.sign(slope.fillna(0).values)

        # Local maximum: slope sign goes from + to - (or + to 0 to -)
        is_local_max = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if sign[i - 1] > 0 and sign[i] <= 0:
                is_local_max[i] = True

        # Backward scan: assign each bar the index of its next local maximum
        next_max_idx = np.full(n, -1, dtype=int)
        last_max = -1
        for i in range(n - 1, -1, -1):
            if is_local_max[i]:
                last_max = i
            next_max_idx[i] = last_max

        # Swing return: log(close[next_peak] / close[t])
        swing_return = np.full(n, np.nan)
        valid = next_max_idx >= 0
        swing_return[valid] = np.log(
            close[next_max_idx[valid]] / np.where(close[valid] > 0, close[valid], np.nan)
        )

        seg[FWD_RETURN_COL] = swing_return
        parts.append(seg)

    df = pd.concat(parts).sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    df[LABEL_COL] = (df[FWD_RETURN_COL] > fee_rt_log).astype(float)
    df.loc[df[FWD_RETURN_COL].isna(), LABEL_COL] = np.nan
    df.loc[df["no_trade"],            LABEL_COL] = np.nan

    return df


# ── BTC cross-symbol momentum ─────────────────────────────────────────────────

def _compute_btc_lags(btc_tmp_path: str) -> pd.DataFrame | None:
    """Load BTCUSD temp file and return a DataFrame of lag returns keyed by timestamp."""
    if not os.path.exists(btc_tmp_path):
        return None
    btc = pd.read_parquet(btc_tmp_path)
    parts = []
    for _, seg in btc.groupby("segment", sort=False):
        seg = seg.copy().sort_values("timestamp")
        for lag in [1, 5, 15, 60]:
            seg[f"btc_ret_{lag}"] = np.log(seg["close"] / seg["close"].shift(lag))
        parts.append(seg)
    btc_ret = pd.concat(parts)[["timestamp"] + list(FEATURE_COLS_CROSS)]
    return btc_ret.drop_duplicates("timestamp")


def _merge_btc_lags(df: pd.DataFrame, btc_ret: pd.DataFrame | None) -> pd.DataFrame:
    """Merge precomputed BTC lag returns onto a single-symbol DataFrame."""
    btc_cols = list(FEATURE_COLS_CROSS)
    if btc_ret is None:
        for col in btc_cols:
            df[col] = np.nan
        return df
    df = df.merge(btc_ret, on="timestamp", how="left")
    df.loc[df["symbol"] == "BTCUSD", btc_cols] = np.nan
    return df


# ── Slippage estimate ──────────────────────────────────────────────────────────

def _add_slippage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate per-bar slippage from the bid-ask spread.

    spread_mean has already been normalised by _normalise_micro (divided by
    close), so it is already a dimensionless ratio.  Half the spread is the
    one-way taker cost; we use the full spread as a conservative round-trip
    slippage estimate in log-return units.

    Only present where spread_mean is non-NaN (logged period only).
    Historic rows get NaN — treat as zero slippage or use a constant fallback.
    """
    if "spread_mean" in df.columns:
        # spread_mean is already spread/close after _normalise_micro
        df[SLIPPAGE_COL] = df["spread_mean"]
    else:
        df[SLIPPAGE_COL] = np.nan
    return df


# ── Microstructure normalisation ───────────────────────────────────────────────

def _normalise_micro(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise microstructure features that are still in price units.

    spread_mean is in absolute price units — divide by close so it's a
    dimensionless ratio comparable across markets (same as slippage_pct).
    """
    if "spread_mean" in df.columns and "close" in df.columns:
        df["spread_mean"] = df["spread_mean"] / df["close"]
    return df


# ── Dtype optimisation ─────────────────────────────────────────────────────────

def _optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce in-memory footprint without losing meaningful precision.
      float64 → float32  (halves float memory; precision sufficient for normalised features)
      int64   → int32    (segment IDs never exceed 2^31)
      object  → category (symbol column: ~126 unique strings repeated 1M+ times)
    Saves ~4GB on the 135M-row dataset vs the default mixed-dtype output.
    """
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = df[col].astype("int32")
    if "symbol" in df.columns and df["symbol"].dtype == object:
        df["symbol"] = df["symbol"].astype("category")
    return df


# ── Parallel worker ────────────────────────────────────────────────────────────
# Must be a top-level function so ProcessPoolExecutor can pickle it.

def _process_market(
    sym:                str,
    horizon:            int,
    fee_rt_log:         float,
    add_indicators:     bool,
    add_microstructure: bool,
    min_rows:           int,
    min_positive_rate:  float,
    label_mode:         str  = "fixed_horizon",
    ema_period:         int  = 30,
) -> tuple[str, pd.DataFrame | None, str | None]:
    """
    Load and process one market. Returns (sym, df, skip_reason).
    df is None if the market should be skipped.
    """
    try:
        df = load_market(sym, add_indicators=add_indicators, add_microstructure=add_microstructure)
    except Exception as exc:
        return sym, None, f"load failed: {exc}"

    if label_mode == "ema_segment":
        df = _add_ema_segment_labels(df, ema_period=ema_period, fee_rt_log=fee_rt_log)
    elif label_mode == "touch":
        df = _add_touch_labels(df, horizon=horizon, fee_rt_log=fee_rt_log)
    else:
        df = _add_labels(df, horizon=horizon, fee_rt_log=fee_rt_log)
    df = _normalise_micro(df)
    df = _add_slippage(df)

    labelled   = df[LABEL_COL].notna()
    n_labelled = int(labelled.sum())

    if n_labelled < min_rows:
        return sym, None, f"only {n_labelled} labelled rows (min {min_rows})"

    pos_rate = float(df.loc[labelled, LABEL_COL].mean())
    if pos_rate < min_positive_rate:
        return sym, None, f"positive rate {pos_rate:.3f} < {min_positive_rate}"

    # Drop intermediate columns and downcast to float32 before pickling back.
    # This halves the IPC cost and the main process memory footprint.
    keep = [c for c in _KEEP_COLS if c in df.columns]
    df = df[keep].copy()
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype("float32")

    return sym, df, None


# ── Main entry point ───────────────────────────────────────────────────────────

def build_dataset(
    symbols:            list[str] | None = None,
    horizon:            int   = 30,
    fee_rt_log:         float = FEE_RT_LOG,
    add_indicators:     bool  = True,
    add_microstructure: bool  = True,
    min_rows:           int   = 5_000,      # drop markets with fewer usable rows
    min_positive_rate:  float = 0.01,       # drop markets where label=1 is rarer than this
    max_workers:        int   = 4,          # parallel processes; lower = less peak RAM
    save_path:          str | None = None,  # if set, save to parquet at this path
    start_date:         str | None = None,  # e.g. "2021-01-01" — drop data before this date
    label_mode:         str   = "fixed_horizon",  # "fixed_horizon", "touch", or "ema_segment"
    ema_period:         int   = 30,               # EMA period for ema_segment mode
    verbose:            bool  = True,
    tmp_dir:            str | None = None,  # temp dir for incremental writes; auto-derived from save_path
) -> pd.DataFrame | None:
    """
    Build a cross-sectional training DataFrame from all available markets.

    Parameters
    ----------
    symbols : list[str] or None
        Markets to include. None = all available markets.
    horizon : int
        Forward-return horizon in minutes. Label = 1 if log-return over
        the next `horizon` bars exceeds the round-trip fee hurdle.
    fee_rt_log : float
        Round-trip fee in log-return units. Default: log(1.008).
    min_rows : int
        Markets with fewer labelled rows are excluded (too little data to
        learn from). Default 5,000 ≈ ~3.5 days of 1-min bars.
    min_positive_rate : float
        Markets where fewer than this fraction of labels are 1 are excluded.
        Very low positive rates make gradient-based learning unstable.
    verbose : bool
        Print per-market loading status.

    Returns
    -------
    pd.DataFrame
        Stacked DataFrame with all markets. Columns include:
          - timestamp, open, high, low, close, volume, count
          - all features in FEATURE_COLS_ALL (some NaN for historic rows)
          - 'label'       : binary label (NaN for masked rows)
          - 'fwd_return'  : raw log-return over horizon (for PnL simulation)
          - 'slippage_pct': spread/close per bar (NaN for historic rows)
          - 'symbol'      : market identifier
          - 'segment'     : gap-segment ID (per market, starts at 0)
          - 'no_trade'    : True for zero-volume (forward-filled) candles
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if symbols is None:
        symbols = available_markets()

    # ── Temp dir setup (incremental write + resume support) ────────────────────
    if tmp_dir is None and save_path is not None:
        tmp_dir = save_path + "_tmp"
    if tmp_dir is not None:
        os.makedirs(tmp_dir, exist_ok=True)

    skipped:   list[tuple[str, str]] = []
    completed: list[str] = []
    loaded = 0

    # Resume: skip symbols whose temp files already exist
    if tmp_dir is not None:
        resume = [s for s in symbols if os.path.exists(os.path.join(tmp_dir, f"{s}.parquet"))]
        pending = [s for s in symbols if s not in set(resume)]
        if resume and verbose:
            print(f"Resuming — {len(resume)} symbols already done, {len(pending)} remaining.")
        completed.extend(resume)
        loaded += len(resume)
    else:
        pending = symbols

    worker_kwargs = dict(
        horizon=horizon,
        fee_rt_log=fee_rt_log,
        add_indicators=add_indicators,
        add_microstructure=add_microstructure,
        min_rows=min_rows,
        min_positive_rate=min_positive_rate,
        label_mode=label_mode,
        ema_period=ema_period,
    )

    # ── Process symbols in parallel, writing each to disk immediately ──────────
    all_parts: list[pd.DataFrame] = []   # only used when tmp_dir is None

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_process_market, sym, **worker_kwargs): sym
            for sym in pending
        }
        with tqdm(total=len(futures), desc="Loading markets", unit="market") as pbar:
            for future in as_completed(futures):
                sym, df, skip_reason = future.result()
                pbar.update(1)

                if skip_reason is not None:
                    skipped.append((sym, skip_reason))
                    if verbose:
                        tqdm.write(f"{sym:<12}  SKIP  {skip_reason}")
                    continue

                labelled   = df[LABEL_COL].notna()
                n_labelled = int(labelled.sum())
                pos_rate   = float(df.loc[labelled, LABEL_COL].mean())
                loaded += 1

                if verbose:
                    tqdm.write(
                        f"{sym:<12}  rows={len(df):>7,}  labelled={n_labelled:>7,}"
                        f"  pos={pos_rate:.3f}"
                        f"  segs={df['segment'].nunique()}"
                    )

                if tmp_dir is not None:
                    # Write to temp file and free RAM immediately
                    tmp_path = os.path.join(tmp_dir, f"{sym}.parquet")
                    df.to_parquet(tmp_path, index=False)
                    completed.append(sym)
                    del df
                else:
                    all_parts.append(df)
                    completed.append(sym)

    if not completed:
        raise RuntimeError("No markets passed quality filters — check your data paths.")

    if verbose:
        print(f"\nLoaded {loaded} markets  |  skipped {len(skipped)}")
        if skipped:
            print("Skipped markets:")
            for sym, reason in skipped:
                print(f"  {sym:<12}  {reason}")

    # ── Final pass: merge BTC lags and write output ────────────────────────────
    if save_path is not None and tmp_dir is not None:
        btc_tmp = os.path.join(tmp_dir, "BTCUSD.parquet")
        btc_ret = _compute_btc_lags(btc_tmp)
        if btc_ret is None and verbose:
            print("BTCUSD not found in temp dir — btc_ret_* features will be NaN.")

        cutoff_ts = pd.Timestamp(start_date, tz="UTC") if start_date else None
        out_tmp   = save_path + ".writing"

        writer = None
        try:
            for sym in sorted(completed):
                df_sym = pd.read_parquet(os.path.join(tmp_dir, f"{sym}.parquet"))
                if cutoff_ts is not None:
                    df_sym = df_sym[df_sym["timestamp"] >= cutoff_ts]
                df_sym = _merge_btc_lags(df_sym, btc_ret)
                df_sym = _optimize_dtypes(df_sym)
                table = pa.Table.from_pandas(df_sym, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_tmp, table.schema)
                writer.write_table(table)
                del df_sym
        finally:
            if writer is not None:
                writer.close()

        os.replace(out_tmp, save_path)
        if verbose:
            print(f"Saved to {save_path}")

        # Clean up temp dir
        for sym in completed:
            tmp_path = os.path.join(tmp_dir, f"{sym}.parquet")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass   # not empty — leave it

        return None   # data is on disk; caller should read from save_path if needed

    # ── In-memory path (no save_path or no tmp_dir) ───────────────────────────
    stacked = pd.concat(all_parts, ignore_index=True)
    stacked = stacked.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    # BTC lags in-memory: extract from stacked directly (original approach)
    btc = stacked[stacked["symbol"] == "BTCUSD"].copy()
    if len(btc) > 0:
        parts = []
        for _, seg in btc.groupby("segment", sort=False):
            seg = seg.copy().sort_values("timestamp")
            for lag in [1, 5, 15, 60]:
                seg[f"btc_ret_{lag}"] = np.log(seg["close"] / seg["close"].shift(lag))
            parts.append(seg)
        btc_ret_mem = pd.concat(parts)[["timestamp"] + list(FEATURE_COLS_CROSS)]
        btc_ret_mem = btc_ret_mem.drop_duplicates("timestamp")
    else:
        btc_ret_mem = None
    stacked = _merge_btc_lags(stacked, btc_ret_mem)
    stacked = _optimize_dtypes(stacked)

    if start_date is not None:
        cutoff = pd.Timestamp(start_date, tz="UTC")
        stacked = stacked[stacked["timestamp"] >= cutoff].reset_index(drop=True)

    # ── Swing labels ───────────────────────────────────────────────────────────
    try:
        from experimental.add_swing_labels import _apply_group as _swing_apply_group
        if verbose:
            print("Computing swing labels...")
        groups = stacked.groupby(["symbol", "segment"], sort=False, observed=True)
        label_parts = [
            _swing_apply_group(grp, threshold=0.04, entry_window=2, exit_window=2)
            for _, grp in groups
        ]
        stacked["label_swing"] = pd.concat(label_parts).reindex(stacked.index)
        stacked["label_swing_entry"] = np.nan
        stacked.loc[stacked["label_swing"] == 2.0, "label_swing_entry"] = 1.0
        stacked.loc[stacked["label_swing"] == 0.0, "label_swing_entry"] = 0.0
        stacked["label_swing_exit"] = np.nan
        stacked.loc[stacked["label_swing"] == 0.0, "label_swing_exit"] = 1.0
        stacked.loc[stacked["label_swing"] == 2.0, "label_swing_exit"] = 0.0
        if verbose:
            n = len(stacked)
            print(f"  enter(2): {(stacked['label_swing']==2).sum():,}  "
                  f"hold(1): {(stacked['label_swing']==1).sum():,}  "
                  f"avoid(0): {(stacked['label_swing']==0).sum():,}  "
                  f"NaN: {stacked['label_swing'].isna().sum():,}")
    except Exception as e:
        if verbose:
            print(f"Warning: swing labels skipped ({e})")

    if save_path is not None:
        stacked.to_parquet(save_path, index=False)
        if verbose:
            print(f"Saved to {save_path}")

    return stacked


# ── Convenience ────────────────────────────────────────────────────────────────

def label_col(horizon: int) -> str:
    """Return the label column name for a given horizon (for documentation)."""
    return LABEL_COL  # always 'label' — horizon is baked into the dataset at build time
