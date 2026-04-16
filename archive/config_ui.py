"""
Configuration UI for the algo trading pipeline.

Usage:
    streamlit run config_ui.py
"""

import glob
import json
import os
import streamlit as st

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
DATA_DIR    = "/home/severin/algo_trading/data"
BASE_DIR    = "/home/severin/algo_trading"


def load() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def save(cfg: dict):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def available_parquets() -> list[str]:
    top   = glob.glob(os.path.join(BASE_DIR, "*.parquet"))
    data  = glob.glob(os.path.join(DATA_DIR, "*.parquet"))
    regs  = glob.glob(os.path.join(DATA_DIR, "regimes", "*.parquet"))
    return sorted(top + data + regs)


# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Trading Config", layout="wide")
st.title("Pipeline Configuration")
st.caption(f"Editing: `{CONFIG_PATH}`")

cfg = load()
parquets = available_parquets()

# ── Shared ────────────────────────────────────────────────────────────────────

st.header("Shared")
st.caption("Used by: lgbm_sweep · fold_sweep · orchestrator · split_by_regime · feature_analysis")

col1, col2 = st.columns(2)

with col1:
    parquet_options = parquets if parquets else [cfg["shared"]["parquet"]]
    current = cfg["shared"]["parquet"]
    if current not in parquet_options:
        parquet_options = [current] + parquet_options
    cfg["shared"]["parquet"] = st.selectbox(
        "Parquet dataset", parquet_options,
        index=parquet_options.index(current),
    )
    cfg["shared"]["horizon"] = st.number_input(
        "Horizon (bars)", min_value=1, max_value=1440,
        value=cfg["shared"]["horizon"],
    )
    cfg["shared"]["cutoff"] = st.text_input(
        "Cutoff date (YYYY-MM-DD)", value=cfg["shared"]["cutoff"],
    )

with col2:
    cfg["shared"]["label"] = st.selectbox(
        "Label column", ["label", "label_dz"],
        index=["label", "label_dz"].index(cfg["shared"]["label"]),
        help="label = standard binary  |  label_dz = dead-zone (NaN for ambiguous bars)",
    )
    cfg["shared"]["max_trades_per_day"] = st.number_input(
        "Max trades per day (per symbol)", min_value=0, max_value=50,
        value=cfg["shared"]["max_trades_per_day"] or 0,
        help="0 = unlimited. Prevents compounding blowup on high-activity folds.",
    )
    cfg["shared"]["results_dir"] = st.text_input(
        "Results directory", value=cfg["shared"]["results_dir"],
    )

st.divider()

# ── lgbm_sweep.py ─────────────────────────────────────────────────────────────

st.header("lgbm_sweep.py")
st.caption("LightGBM walk-forward sweep — fast diagnostic baseline")

col1, col2 = st.columns(2)

with col1:
    cfg["lgbm_sweep"]["max_train_rows"] = st.number_input(
        "Max training rows per fold", min_value=10000, max_value=2000000,
        value=cfg["lgbm_sweep"]["max_train_rows"], step=50000,
        help="Cap to keep each fold under ~30s. Randomly sampled if exceeded.",
    )
    cfg["lgbm_sweep"]["n_estimators"] = st.number_input(
        "N estimators (max trees)", min_value=50, max_value=2000,
        value=cfg["lgbm_sweep"]["n_estimators"], step=50,
    )

with col2:
    cfg["lgbm_sweep"]["learning_rate"] = st.slider(
        "Learning rate", min_value=0.001, max_value=0.3,
        value=cfg["lgbm_sweep"]["learning_rate"], step=0.005, format="%.3f",
    )
    cfg["lgbm_sweep"]["num_leaves"] = st.number_input(
        "Num leaves", min_value=8, max_value=256,
        value=cfg["lgbm_sweep"]["num_leaves"], step=8,
        help="Controls tree complexity. Higher = more expressive but slower and more prone to overfit.",
    )

st.divider()

# ── fold_sweep.py ─────────────────────────────────────────────────────────────

st.header("fold_sweep.py")
st.caption("Full 60-fold walk-forward sweep with TCN model")

col1, col2 = st.columns(2)

with col1:
    cfg["fold_sweep"]["seq_len"] = st.number_input(
        "Sequence length (bars)", min_value=10, max_value=1440,
        value=cfg["fold_sweep"]["seq_len"],
        help="Number of historical bars fed to the TCN per prediction.",
    )

with col2:
    cfg["fold_sweep"]["epochs"] = st.number_input(
        "Epochs per fold", min_value=1, max_value=200,
        value=cfg["fold_sweep"]["epochs"],
    )

st.divider()

# ── batch_test.py ─────────────────────────────────────────────────────────────

st.header("batch_test.py")
st.caption("Grid search over horizon × seq_len combinations on a single fold")

col1, col2 = st.columns(2)

with col1:
    cfg["batch_test"]["fold_idx"] = st.number_input(
        "Fold index (0-based)", min_value=0, max_value=59,
        value=cfg["batch_test"]["fold_idx"],
        help="Which fold to evaluate on. Fold 29 = fold 30 (mid-range, harder regime).",
    )
    cfg["batch_test"]["epochs"] = st.number_input(
        "Epochs per run", min_value=1, max_value=100,
        value=cfg["batch_test"]["epochs"],
    )

with col2:
    horizons_str = st.text_input(
        "Horizons to test (comma-separated)",
        value=", ".join(str(h) for h in cfg["batch_test"]["horizons"]),
    )
    try:
        cfg["batch_test"]["horizons"] = [int(h.strip()) for h in horizons_str.split(",")]
    except ValueError:
        st.warning("Horizons must be comma-separated integers")

    seq_mults_str = st.text_input(
        "Seq length multipliers (comma-separated)",
        value=", ".join(str(m) for m in cfg["batch_test"]["seq_mults"]),
    )
    try:
        cfg["batch_test"]["seq_mults"] = [int(m.strip()) for m in seq_mults_str.split(",")]
    except ValueError:
        st.warning("Seq mults must be comma-separated integers")

st.divider()

# ── split_by_regime.py ────────────────────────────────────────────────────────

st.header("split_by_regime.py")
st.caption("Splits dataset into per-regime parquets for isolated training")

col1, col2 = st.columns(2)

with col1:
    cfg["split_by_regime"]["regime_bars"] = st.number_input(
        "Regime window (bars)", min_value=60, max_value=2880,
        value=cfg["split_by_regime"]["regime_bars"], step=60,
        help="Trailing window used to compute direction. 480 = 8h for h=60 horizon.",
    )
    cfg["split_by_regime"]["min_rows"] = st.number_input(
        "Min labelled rows to save", min_value=1000, max_value=100000,
        value=cfg["split_by_regime"]["min_rows"], step=1000,
    )

with col2:
    cfg["split_by_regime"]["bull_thresh"] = st.slider(
        "Bull threshold (trailing return)", min_value=0.001, max_value=0.05,
        value=cfg["split_by_regime"]["bull_thresh"], step=0.001, format="%.3f",
    )
    cfg["split_by_regime"]["bear_thresh"] = st.slider(
        "Bear threshold (trailing return)", min_value=-0.05, max_value=-0.001,
        value=cfg["split_by_regime"]["bear_thresh"], step=0.001, format="%.3f",
    )
    cfg["split_by_regime"]["stats_label"] = st.selectbox(
        "Stats label (summary printout only)", ["label", "label_dz"],
        index=["label", "label_dz"].index(cfg["split_by_regime"]["stats_label"]),
    )

st.divider()

# ── exit_sweep.py ─────────────────────────────────────────────────────────────

st.header("exit_sweep.py")
st.caption("Sweep exit strategy params on saved predictions — no retraining needed")

col1, col2 = st.columns(2)

with col1:
    tp_str = st.text_input(
        "TP multipliers (comma-separated)",
        value=", ".join(str(x) for x in cfg["exit_sweep"]["tp_multipliers"]),
        help="Multiples of the round-trip fee hurdle used as take-profit targets.",
    )
    try:
        cfg["exit_sweep"]["tp_multipliers"] = [float(x.strip()) for x in tp_str.split(",")]
    except ValueError:
        st.warning("TP multipliers must be comma-separated numbers")

with col2:
    trail_str = st.text_input(
        "Trail stop distances % (comma-separated, 0 = disabled)",
        value=", ".join(str(x) for x in cfg["exit_sweep"]["trail_pcts"]),
    )
    try:
        cfg["exit_sweep"]["trail_pcts"] = [float(x.strip()) for x in trail_str.split(",")]
    except ValueError:
        st.warning("Trail pcts must be comma-separated numbers")

st.divider()

# ── orchestrator.py ───────────────────────────────────────────────────────────

st.header("orchestrator.py")
st.caption("Overnight pipeline runner")

cfg["orchestrator"]["skip_build"] = st.checkbox(
    "Skip dataset build (use if parquet already exists)",
    value=cfg["orchestrator"]["skip_build"],
)

st.divider()

# ── Save ──────────────────────────────────────────────────────────────────────

if st.button("Save config", type="primary", use_container_width=True):
    save(cfg)
    st.success(f"Saved to {CONFIG_PATH}")
    st.balloons()
