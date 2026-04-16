"""
Label quality diagnostics — run before committing to a full training run.

Usage:
    python label_diagnostics.py dataset_touch60.parquet
    # or from another script:
    from label_diagnostics import label_diagnostics
    label_diagnostics(df)
"""

import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from dataset import LABEL_COL, FWD_RETURN_COL
from data_loader import FEATURE_COLS_ALL


def label_diagnostics(
    df:           pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS_ALL,
    label_col:    str       = LABEL_COL,
    fwd_col:      str       = FWD_RETURN_COL,
    sample_n:     int       = 200_000,   # cap rows for speed; None = use all
) -> dict:
    """
    Run four quick label-quality checks and print a summary.

    Checks
    ------
    1. Conditional return separation  — are fwd_return distributions for
       label=0 and label=1 meaningfully different?
    2. Mutual information             — how much do features share with label?
    3. Logistic regression AUC        — can a linear model beat chance?
    4. Label autocorrelation          — is there temporal structure in the label?

    Returns
    -------
    dict with keys: pos_rate, return_sep_ratio, mean_mi, top_features,
                    logreg_auc, label_autocorr_1, label_autocorr_5
    """
    labelled_idx = df.index[df[label_col].notna()]

    if len(labelled_idx) == 0:
        print("No labelled rows found.")
        return {}

    # ── Subsample index first, then copy only those rows ─────────────────────
    if sample_n is not None and len(labelled_idx) > sample_n:
        labelled_idx = pd.Index(
            np.random.default_rng(42).choice(labelled_idx, size=sample_n, replace=False)
        )
    df = df.loc[labelled_idx].copy()

    y = df[label_col].values.astype(int)
    pos_rate = y.mean()

    print("=" * 60)
    print("LABEL DIAGNOSTICS")
    print("=" * 60)
    print(f"  Labelled rows : {len(df):,}  (sampled from full set)")
    print(f"  Positive rate : {pos_rate:.3f}  ({pos_rate*100:.1f}%)")

    results = {"pos_rate": pos_rate}

    # ── 1. Conditional return separation ─────────────────────────────────────
    print("\n── 1. Conditional return separation ──")
    r0 = df.loc[y == 0, fwd_col].values
    r1 = df.loc[y == 1, fwd_col].values

    m0, s0 = r0.mean(), r0.std()
    m1, s1 = r1.mean(), r1.std()

    # Separation ratio: difference in means relative to average spread
    sep_ratio = (m1 - m0) / ((s0 + s1) / 2 + 1e-9)

    print(f"  label=0  mean={m0*100:+.4f}%  std={s0*100:.4f}%  n={len(r0):,}")
    print(f"  label=1  mean={m1*100:+.4f}%  std={s1*100:.4f}%  n={len(r1):,}")
    print(f"  Separation ratio (higher is better): {sep_ratio:.3f}")
    print(f"  Interpretation: {'GOOD (>0.5)' if sep_ratio > 0.5 else 'WEAK (0.1-0.5)' if sep_ratio > 0.1 else 'POOR (<0.1)'}")

    results["return_sep_ratio"] = sep_ratio

    with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
        f.write("\n── 1. Conditional return separation ──\n")
        f.write(f"  label=0  mean={m0*100:+.4f}%  std={s0*100:.4f}%  n={len(r0):,}\n")
        f.write(f"  label=1  mean={m1*100:+.4f}%  std={s1*100:.4f}%  n={len(r1):,}\n")
        f.write(f"  Separation ratio (higher is better): {sep_ratio:.3f}\n")
        f.write(f"  Interpretation: {'GOOD (>0.5)\n' if sep_ratio > 0.5 else 'WEAK (0.1-0.5)\n' if sep_ratio > 0.1 else 'POOR (<0.1)\n'}")

    # ── 2. Mutual information ─────────────────────────────────────────────────
    print("\n── 2. Mutual information (features → label) ──")
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    mi = mutual_info_classif(X, y, discrete_features=False, random_state=42)
    mi_series = pd.Series(mi, index=available).sort_values(ascending=False)

    top_n = 8
    print(f"  Top {top_n} features by MI:")
    for feat, val in mi_series.head(top_n).items():
        bar = "█" * int(val * 500)
        print(f"    {feat:<30}  {val:.5f}  {bar}")
    print(f"  Mean MI across all features: {mi.mean():.5f}")
    print(f"  Interpretation: {'GOOD (>0.002)' if mi.mean() > 0.002 else 'WEAK (0.0005-0.002)' if mi.mean() > 0.0005 else 'POOR (<0.0005)'}")

    results["mean_mi"] = float(mi.mean())
    results["top_features"] = mi_series.head(5).to_dict()


    with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
        f.write("\n── 2. Mutual information (features → label) ──\n")
        f.write(f"  Top {top_n} features by MI:\n")
        for feat, val in mi_series.head(top_n).items():
            bar = "█" * int(val * 500)
            f.write(f"    {feat:<30}  {val:.5f}  {bar}\n")
        f.write(f"  Mean MI across all features: {mi.mean():.5f}\n")
        f.write(f"  Interpretation: {'GOOD (>0.002)\n' if mi.mean() > 0.002 else 'WEAK (0.0005-0.002)\n' if mi.mean() > 0.0005 else 'POOR (<0.0005)\n'}")


    # ── 3. Logistic regression AUC ────────────────────────────────────────────
    print("\n── 3. Logistic regression AUC ──")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Time-ordered split: train on first 70%, test on last 30%
    split = int(len(X_scaled) * 0.7)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    lr = LogisticRegression(max_iter=500, class_weight="balanced", C=0.1)
    lr.fit(X_train, y_train)
    proba = lr.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    print(f"  AUC (logistic regression, time-split): {auc:.4f}")
    print(f"  Interpretation: {'GOOD (>0.55)' if auc > 0.55 else 'WEAK (0.52-0.55)' if auc > 0.52 else 'POOR (<0.52 ≈ random)'}")

    results["logreg_auc"] = float(auc)
    with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
        f.write("\n── 3. Logistic regression AUC ──\n")
        f.write(f"  AUC (logistic regression, time-split): {auc:.4f}\n")
        f.write(f"  Interpretation: {'GOOD (>0.55)\n' if auc > 0.55 else 'WEAK (0.52-0.55)\n' if auc > 0.52 else 'POOR (<0.52 ≈ random)\n'}")
    # ── 4. Label autocorrelation ──────────────────────────────────────────────
    print("\n── 4. Label autocorrelation (per symbol) ──")
    # Compute within each symbol to avoid cross-market contamination
    ac1_vals, ac5_vals = [], []
    for _, grp in df.groupby("symbol"):
        lbl = grp[label_col].values
        if len(lbl) < 20:
            continue
        lbl_centered = lbl - lbl.mean()
        var = np.var(lbl_centered) + 1e-9
        ac1 = float(np.correlate(lbl_centered[1:],  lbl_centered[:-1])[0]  / (len(lbl) * var))
        ac5 = float(np.correlate(lbl_centered[5:],  lbl_centered[:-5])[0]  / (len(lbl) * var))
        ac1_vals.append(ac1)
        ac5_vals.append(ac5)

    mean_ac1 = float(np.mean(ac1_vals)) if ac1_vals else 0.0
    mean_ac5 = float(np.mean(ac5_vals)) if ac5_vals else 0.0
    print(f"  Mean autocorr lag-1 : {mean_ac1:+.4f}")
    print(f"  Mean autocorr lag-5 : {mean_ac5:+.4f}")
    print(f"  Interpretation: {'GOOD (|ac|>0.05)' if abs(mean_ac1) > 0.05 else 'WEAK (0.01-0.05)' if abs(mean_ac1) > 0.01 else 'POOR (<0.01, near-random)'}")
    with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
        f.write("\n── 4. Label autocorrelation (per symbol) ──")
        f.write(f"  Mean autocorr lag-1 : {mean_ac1:+.4f}\n")
        f.write(f"  Mean autocorr lag-5 : {mean_ac5:+.4f}\n")
        f.write(f"  Interpretation: {'GOOD (|ac|>0.05)\n' if abs(mean_ac1) > 0.05 else 'WEAK (0.01-0.05)\n' if abs(mean_ac1) > 0.01 else 'POOR (<0.01, near-random)\n'}")

    results["label_autocorr_1"] = mean_ac1
    results["label_autocorr_5"] = mean_ac5

    # ── Overall verdict ───────────────────────────────────────────────────────
    print("\n── Overall verdict ──")
    score = sum([
        sep_ratio > 0.1,
        mi.mean() > 0.0005,
        auc > 0.52,
        abs(mean_ac1) > 0.01,
    ])
    verdict = {4: "STRONG — worth training", 3: "MODERATE — likely learnable",
               2: "WEAK — marginal, may not train well", 1: "POOR — probably noise",
               0: "VERY POOR — label is noise"}

    print(f"  Checks passed: {score}/4  →  {verdict[score]}")
    print("=" * 60)

    with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
        f.write("\n── Overall verdict ──\n")
        f.write(f"  Checks passed: {score}/4  →  {verdict[score]}\n")
        f.write("=" * 60)
        f.write("\n")

    return results

import gc
import os 
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    # if path is None:
    #     print("Usage: python label_diagnostics.py <parquet_path>")
    #     sys.exit(1)

    files = os.listdir("/home/severin/algo_trading/data")
    for file in files:
        if not file.endswith("parquet"):
            continue
        with open("/home/severin/algo_trading/data/verdicts.txt", "a") as f:
            f.write(f"\n=== {file} ===")
        path = f"/home/severin/algo_trading/data/{file}"
        cutoff = pd.Timestamp("2021-01-01", tz="UTC")
        needed_cols = FEATURE_COLS_ALL + [LABEL_COL, FWD_RETURN_COL, "timestamp", "symbol"]
        try:
            df = pd.read_parquet(
                path,
                columns=[c for c in needed_cols],
                filters=[("timestamp", ">=", cutoff)],
            )
            print(f"Loading {path} ...")

            label_diagnostics(df)
        except:
            continue
        collected = gc.collect()
        print(f"Garbage collector ran: {collected} objects collected")

