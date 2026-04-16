"""
Central configuration loader.

All scripts import their params from here instead of hardcoding at the top.
Edit values via:  streamlit run config_ui.py
Or directly:      config.json
"""

import json
import os
import pandas as pd

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

with open(_CONFIG_PATH) as _f:
    _cfg = json.load(_f)

# ── Shared ────────────────────────────────────────────────────────────────────

PARQUET            = _cfg["shared"]["parquet"]
HORIZON            = _cfg["shared"]["horizon"]
CUTOFF             = pd.Timestamp(_cfg["shared"]["cutoff"])
LABEL              = _cfg["shared"]["label"]
MAX_TRADES_PER_DAY = _cfg["shared"]["max_trades_per_day"] or None
TOP_N_MARKETS      = _cfg["shared"].get("top_n_markets") or None  # None = use all
RESULTS_DIR        = _cfg["shared"]["results_dir"]

# ── lgbm_sweep.py ─────────────────────────────────────────────────────────────

LGBM_MAX_TRAIN_ROWS = _cfg["lgbm_sweep"]["max_train_rows"]
LGBM_N_ESTIMATORS   = _cfg["lgbm_sweep"]["n_estimators"]
LGBM_LEARNING_RATE  = _cfg["lgbm_sweep"]["learning_rate"]
LGBM_NUM_LEAVES     = _cfg["lgbm_sweep"]["num_leaves"]
LGBM_TRAIN_DAYS     = _cfg["lgbm_sweep"]["train_days"]
LGBM_TEST_DAYS      = _cfg["lgbm_sweep"]["test_days"]
LGBM_EXIT_MODE      = _cfg["lgbm_sweep"].get("exit_mode", "fixed")
LGBM_TP_PCT         = _cfg["lgbm_sweep"].get("tp_pct")    # None = fee break-even
LGBM_TRAIL_PCT      = _cfg["lgbm_sweep"].get("trail_pct") # None = disabled
LGBM_MAX_SPREAD     = _cfg["lgbm_sweep"].get("max_spread") # None = no filter
LGBM_FEE_PCT        = _cfg["shared"].get("fee_pct", 0.004)  # per side, Kraken taker default

# ── fold_sweep.py ─────────────────────────────────────────────────────────────

FOLD_SEQ_LEN = _cfg["fold_sweep"]["seq_len"]
FOLD_EPOCHS  = _cfg["fold_sweep"]["epochs"]

# ── batch_test.py ─────────────────────────────────────────────────────────────

BATCH_FOLD_IDX  = _cfg["batch_test"]["fold_idx"]
BATCH_EPOCHS    = _cfg["batch_test"]["epochs"]
BATCH_HORIZONS  = _cfg["batch_test"]["horizons"]
BATCH_SEQ_MULTS = _cfg["batch_test"]["seq_mults"]

# ── split_by_regime.py ────────────────────────────────────────────────────────

REGIME_BARS        = _cfg["split_by_regime"]["regime_bars"]
BULL_THRESH        = _cfg["split_by_regime"]["bull_thresh"]
BEAR_THRESH        = _cfg["split_by_regime"]["bear_thresh"]
REGIME_MIN_ROWS    = _cfg["split_by_regime"]["min_rows"]
REGIME_STATS_LABEL = _cfg["split_by_regime"]["stats_label"]

# ── exit_sweep.py ─────────────────────────────────────────────────────────────

EXIT_TP_MULTIPLIERS = _cfg["exit_sweep"]["tp_multipliers"]
EXIT_TRAIL_PCTS     = _cfg["exit_sweep"]["trail_pcts"]

# ── orchestrator.py ───────────────────────────────────────────────────────────

ORCHESTRATOR_SKIP_BUILD = _cfg["orchestrator"]["skip_build"]
