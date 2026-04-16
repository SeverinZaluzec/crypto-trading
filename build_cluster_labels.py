"""
Add cluster-based labels to an existing orderflow parquet.

Fits K-Means on the feature space, identifies which clusters have
positive vs negative mean forward returns relative to the baseline,
and adds a `label_cluster` column:
  1.0  — bar is in a cluster with above-baseline return expectation
  0.0  — bar is in a cluster with below-baseline return expectation
  NaN  — bar is in a neutral cluster (within dead zone of baseline)

Unlike label_dz (which labels each bar by its own future return),
label_cluster labels by the statistical expectation of bars that
look like this one — less noisy, but requires the cluster structure
to be stable.

Usage:
    python build_cluster_labels.py
    python build_cluster_labels.py --parquet data/orderflow_5m.parquet --n-clusters 8
    python build_cluster_labels.py --n-clusters 10 --dead-zone 0.0002
"""

import argparse
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config
from data_loader import FEATURE_COLS_ALL
from dataset import FWD_RETURN_COL


def run(parquet: str, output: str, n_clusters: int, dead_zone: float):
    print(f"Loading {parquet}...")
    df = pd.read_parquet(parquet)
    print(f"Loaded {len(df):,} rows  ({df['symbol'].nunique()} symbols)")

    # ── Prepare features ─────────────────────────────────────────────────────
    present = [c for c in FEATURE_COLS_ALL if c in df.columns]
    missing = [c for c in FEATURE_COLS_ALL if c not in df.columns]
    if missing:
        print(f"Missing features (will be skipped): {missing}")

    X = df[present].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    fwd = df[FWD_RETURN_COL].values.astype(np.float64)
    baseline = np.nanmean(fwd)
    print(f"Baseline mean fwd return: {baseline:+.6f}")

    # ── Fit K-Means ──────────────────────────────────────────────────────────
    print(f"Fitting K-Means (k={n_clusters})...")
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = km.fit_predict(X_scaled)

    # ── Per-cluster return stats ─────────────────────────────────────────────
    cluster_means = {}
    print("\n── Cluster summary ──────────────────────────────────────────────────")
    print(f"  {'cluster':>7}  {'n_bars':>8}  {'mean_fwd':>10}  {'edge':>10}  label")
    for k in range(n_clusters):
        mask = cluster_ids == k
        ret  = fwd[mask]
        mean = np.nanmean(ret)
        edge = mean - baseline
        cluster_means[k] = mean

        if edge > dead_zone:
            label = "→ 1  (positive)"
        elif edge < -dead_zone:
            label = "→ 0  (negative)"
        else:
            label = "→ NaN (neutral)"

        print(f"  {k:>7}  {mask.sum():>8,}  {mean:>+10.6f}  {edge:>+10.6f}  {label}")

    # ── Assign label_cluster ─────────────────────────────────────────────────
    label_cluster = np.full(len(df), np.nan)
    for k, mean in cluster_means.items():
        edge = mean - baseline
        mask = cluster_ids == k
        if edge > dead_zone:
            label_cluster[mask] = 1.0
        elif edge < -dead_zone:
            label_cluster[mask] = 0.0

    df["label_cluster"] = label_cluster.astype(np.float32)

    n_pos = (label_cluster == 1.0).sum()
    n_neg = (label_cluster == 0.0).sum()
    n_nan = np.isnan(label_cluster).sum()
    print(f"\nlabel_cluster:  pos={n_pos:,} ({n_pos/len(df):.1%})  "
          f"neg={n_neg:,} ({n_neg/len(df):.1%})  "
          f"neutral={n_nan:,} ({n_nan/len(df):.1%})")

    # ── Save model artifacts ─────────────────────────────────────────────────
    model_dir = os.path.join(os.path.dirname(parquet), "cluster_model")
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "kmeans.pkl"), "wb") as f:
        pickle.dump(km, f)
    with open(os.path.join(model_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(model_dir, "cluster_means.pkl"), "wb") as f:
        pickle.dump({"cluster_means": cluster_means, "baseline": baseline,
                     "dead_zone": dead_zone, "features": present}, f)
    print(f"Cluster model saved → {model_dir}/")

    # ── Save parquet ─────────────────────────────────────────────────────────
    print(f"Writing {output}...")
    df.to_parquet(output, index=False)
    print(f"Done → {output}")
    print(f"Total rows: {len(df):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",    default=config.PARQUET)
    parser.add_argument("--output",     default=None,
                        help="Output parquet path. Default: input + '_clustered.parquet'")
    parser.add_argument("--n-clusters", default=8,      type=int)
    parser.add_argument("--dead-zone",  default=0.0001, type=float,
                        help="Min edge vs baseline to assign a label (default: 0.0001)")
    args = parser.parse_args()

    output = args.output or args.parquet.replace(".parquet", "_clustered.parquet")
    run(args.parquet, output, args.n_clusters, args.dead_zone)
