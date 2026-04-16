"""
Column name constants for the orderflow dataset.

The orderflow parquet (built by build_orderflow_dataset.py) uses these names.
Imported by simulator.py, lgbm_sweep.py, and other consumers.
"""

LABEL_COL         = "label_dz"       # binary 1/0/NaN — dead-zone filtered
LABEL_DZ_COL      = "label_dz"       # same column; kept for backwards compat
LABEL_CLUSTER_COL = "label_cluster"  # cluster-based label (build_cluster_labels.py)
FWD_RETURN_COL    = "label_fwd"      # raw log-return over HORIZON bars (for PnL sim)
SLIPPAGE_COL      = "slippage_pct"   # not present in orderflow parquet — simulator handles NaN
