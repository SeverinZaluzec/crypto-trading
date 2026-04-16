"""
Unsupervised feature diagnostic.

Clusters bars by their feature values and checks whether any clusters
have consistently higher/lower forward returns than the baseline.

If clusters show meaningful return separation → the features contain
signal that the label/model might not be capturing.
If all clusters have ~0 mean return → the features don't predict price.

Usage:
    python feature_diagnostic.py
    python feature_diagnostic.py --parquet data/orderflow_5m.parquet --n-clusters 8
    python feature_diagnostic.py --symbols ETHUSD SOLUSD XRPUSD
"""

import argparse
import numpy as np
import pandas as pd
import duckdb
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config
from data_loader import FEATURE_COLS_ALL
from dataset import FWD_RETURN_COL


def run(parquet: str, n_clusters: int, symbols: list[str] | None, sample: int):
    # ── Load data ────────────────────────────────────────────────────────────
    feature_cols = FEATURE_COLS_ALL
    needed = feature_cols + [FWD_RETURN_COL, "symbol", "timestamp"]
    col_sql = ", ".join(f'"{c}"' for c in needed)

    sym_filter = ""
    if symbols:
        sym_list = ", ".join(f"'{s}'" for s in symbols)
        sym_filter = f"AND symbol IN ({sym_list})"

    print(f"Loading up to {sample:,} rows from {parquet}...")
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    df = con.execute(f"""
        SELECT * FROM (
            SELECT {col_sql} FROM read_parquet('{parquet}')
            WHERE "{FWD_RETURN_COL}" IS NOT NULL
              {sym_filter}
        ) USING SAMPLE {sample} ROWS (reservoir, 42)
    """).df()
    con.close()

    print(f"Loaded {len(df):,} rows  ({df['symbol'].nunique()} symbols)")

    # ── Prepare features ─────────────────────────────────────────────────────
    present = [c for c in feature_cols if c in df.columns]
    X = df[present].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    fwd = df[FWD_RETURN_COL].values.astype(np.float64)

    # ── K-Means clustering ───────────────────────────────────────────────────
    print(f"\nClustering into {n_clusters} clusters...")
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)

    # ── Per-cluster return stats ─────────────────────────────────────────────
    baseline_mean = fwd.mean()
    baseline_std  = fwd.std()

    rows = []
    for k in range(n_clusters):
        mask = labels == k
        ret  = fwd[mask]
        rows.append({
            "cluster":     k,
            "n_bars":      mask.sum(),
            "mean_fwd":    ret.mean(),
            "median_fwd":  np.median(ret),
            "std_fwd":     ret.std(),
            "pct_positive": (ret > 0).mean(),
            "edge_vs_base": ret.mean() - baseline_mean,
        })

    results = pd.DataFrame(rows).sort_values("mean_fwd", ascending=False)

    print(f"\nBaseline mean fwd return: {baseline_mean:+.5f}  (std: {baseline_std:.5f})")
    print(f"\n── Cluster return distribution ─────────────────────────────────────")
    print(results.to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    # ── Top distinguishing features per cluster ──────────────────────────────
    print(f"\n── Top/bottom clusters by mean forward return ──────────────────────")
    top_k    = results.iloc[0]["cluster"].astype(int)
    bottom_k = results.iloc[-1]["cluster"].astype(int)

    for label, k in [("BEST cluster", top_k), ("WORST cluster", bottom_k)]:
        mask        = labels == k
        feat_means  = X_scaled[mask].mean(axis=0)
        base_means  = X_scaled.mean(axis=0)
        deviation   = feat_means - base_means
        top_feats   = np.argsort(np.abs(deviation))[::-1][:5]
        print(f"\n{label} (k={k}, mean_fwd={fwd[mask].mean():+.5f}):")
        for i in top_feats:
            print(f"  {present[i]:<30s}  cluster_mean={feat_means[i]:+.3f}  "
                  f"baseline={base_means[i]:+.3f}  delta={deviation[i]:+.3f}")

    # ── Signal strength summary ──────────────────────────────────────────────
    spread = results["mean_fwd"].max() - results["mean_fwd"].min()
    n_stds = spread / (baseline_std / np.sqrt(len(df) / n_clusters))
    print(f"\n── Signal summary ──────────────────────────────────────────────────")
    print(f"  Return spread (best - worst cluster): {spread:+.5f}")
    print(f"  Approx t-stat of spread:              {n_stds:.2f}")
    if n_stds > 3:
        print("  → Meaningful feature-return relationship exists")
    elif n_stds > 1.5:
        print("  → Weak signal — may be noise, may be worth exploring")
    else:
        print("  → No meaningful signal — features don't predict returns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",    default=config.PARQUET)
    parser.add_argument("--n-clusters", default=8,       type=int)
    parser.add_argument("--sample",     default=500_000, type=int,
                        help="Max rows to sample for clustering (default: 500k)")
    parser.add_argument("--symbols",    nargs="+",       default=None,
                        help="Limit to specific symbols e.g. --symbols ETHUSD SOLUSD")
    args = parser.parse_args()

    run(
        parquet    = args.parquet,
        n_clusters = args.n_clusters,
        symbols    = args.symbols,
        sample     = args.sample,
    )
